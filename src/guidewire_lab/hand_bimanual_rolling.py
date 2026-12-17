"""Bimanual zero-damping in-hand rolling: right hand rolls 8-DoF, left hand relays hold during regrasp.

Zero fixture motor AND zero fixture bearing damping (stiffness=0, damping=0, maxForce=0).
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .hand_rotation import JointTree, material_spin


class HandBimanualRolling:
    """Right-hand 8-DoF rolling + left-hand relay pinch to prevent elastic rebound without bearing damping."""

    def __init__(self, stage, cfg, out, visual_paths):
        from pxr import UsdPhysics, UsdShade, PhysxSchema, UsdGeom, Gf
        from .assets import ROOT

        self.cfg = cfg
        self.out = out
        self.stage = stage
        self.visual_paths = list(visual_paths)
        self.collision_enabled = True
        self.reference = None
        self.rows = []
        self.requested_angle = float(np.deg2rad(cfg.get('hand_rotation_degrees', 60.0)))

        self.r_plan = json.loads((ROOT / cfg.get('hand_plan_path', 'configs/hand_cap_contact_plans/rolling_pinch.json')).read_text(encoding='utf-8'))
        self.l_plan = json.loads((ROOT / cfg.get('left_relay_plan_path', 'configs/hand_cap_contact_plans/left_relay_hold.json')).read_text(encoding='utf-8'))
        (out / 'hand_plan.json').write_text(json.dumps(dict(right=self.r_plan, left=self.l_plan), indent=2))

        # Assemble both arms in their initial open postures before creating PhysX views
        init_map = {}
        init_map.update(self.r_plan['closed'])
        init_map.update(dict(zip(self.r_plan['finger_names'],self.r_plan['finger_closed_waypoints'][-1])))
        init_map.update(self.r_plan.get('arm_fixed', {}))
        init_map.update(self.l_plan['open'])
        l_arm_init = self.l_plan.get('arm_open', self.l_plan['arm_waypoints'][0])
        init_map.update(dict(zip(self.l_plan['arm_names'], l_arm_init)))

        for p in stage.Traverse():
            if p.GetName() in init_map and p.IsA(UsdPhysics.RevoluteJoint):
                p.GetAttribute('state:angular:physics:position').Set(float(np.rad2deg(init_map[p.GetName()])))

        tree = JointTree(stage)
        values = {**tree.initial, **init_map}
        bodies = [
            p for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) in tree.world
            and any(k in str(p.GetPath()) for k in ('/Base_R', '/Base_L', '/marvin/wujihand/', '/marvin/wujihand_left/'))
        ]
        poses = tree.forward(values, [str(p.GetPath()) for p in bodies])
        for p, pose in zip(bodies, poses):
            xf = UsdGeom.Xformable(p)
            xf.MakeMatrixXform().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
            xf.SetResetXformStack(True)

        # Shared high-friction physics material for both hands and torquer body
        material = UsdShade.Material.Define(stage, '/IdealBench/HandToolMaterial')
        m = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        mu = float(cfg.get('hand_tool_mu', 0.9))
        m.CreateStaticFrictionAttr(mu)
        m.CreateDynamicFrictionAttr(mu)
        m.CreateRestitutionAttr(0.0)

        for path in self.visual_paths:
            p = stage.GetPrimAtPath(path)
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
            c = PhysxSchema.PhysxCollisionAPI.Apply(p)
            c.CreateContactOffsetAttr(0.00015)
            c.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose='physics')

        for p in stage.Traverse():
            sp = str(p.GetPath())
            if (sp.startswith('/marvin/wujihand/') or sp.startswith('/marvin/wujihand_left/')) and p.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI.Apply(p)
                c.CreateContactOffsetAttr(0.00015)
                c.CreateRestOffsetAttr(0.0)
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose='physics')

        # Strictly ZERO rotational motor AND ZERO bearing damping!
        joint = stage.GetPrimAtPath('/IdealBench/Fixture')
        rot_drv = UsdPhysics.DriveAPI(joint, 'rotX')
        rot_drv.GetStiffnessAttr().Set(0.0)
        rot_drv.GetDampingAttr().Set(0.0)
        rot_drv.GetMaxForceAttr().Set(0.0)
        rot_drv.CreateTargetVelocityAttr(0.0)
        drv=UsdPhysics.DriveAPI(joint,'transX')
        drv.GetStiffnessAttr().Set(0.)
        drv.GetDampingAttr().Set(0.)
        drv.GetMaxForceAttr().Set(0.)
        UsdPhysics.Joint(joint).CreateJointEnabledAttr(False)
        self.between=[]
        self.samples=[]
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and '/marvin/wujihand' in str(prim.GetPath()):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateMaxDepenetrationVelocityAttr(.03)
        body = stage.GetPrimAtPath('/IdealBench/Torquer')
        body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        body_api.CreateSolverPositionIterationCountAttr(32)
        body_api.CreateSolverVelocityIterationCountAttr(8)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)

        self.contacts = []
        self.callback_error = None
        import omni.physx
        from pxr import PhysicsSchemaTools

        def on_contact(headers, data):
            try:
                for h in headers:
                    if not hasattr(self,'seen'):self.seen=set()
                    paths = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0, h.actor1)]
                    if h.num_contact_data and tuple(paths) not in self.seen:
                        self.seen.add(tuple(paths)); print('PAIR',*[a.split('/')[-1] for a in paths],flush=True)
                    if any('/marvin/wujihand/' in a for a in paths) and any('/marvin/wujihand_left/' in a for a in paths):
                        self.between.append((paths,h.num_contact_data))
                    if not any('/IdealBench/Torquer' == p for p in paths):
                        continue
                    if not any(('/marvin/wujihand/' in p or '/marvin/wujihand_left/' in p) for p in paths):
                        continue
                    for c in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]:
                        self.contacts.append(dict(
                            actors=paths,
                            impulse=list(c.impulse),
                            normal=list(c.normal),
                            position=list(c.position),
                        ))
            except Exception as exc:
                self.callback_error = repr(exc)

        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    def bind(self, robot, q_init):
        self.robot = robot
        self.initial = q_init.clone()
        self.target = q_init.clone()
        self.indices = {name: i for i, name in enumerate(robot.joint_names)}
        self.robot_states = []
        self.phase = 'WAIT'
        self.phase_start = 0.0
        self.stroke_index = 0
        self.u_cur = 0.0
        self.reset_from_u = 0.0
        self.measured_angle = 0.0
        self.prev_raw_angle = None
        self.unwrapped_angle = 0.0
        self.desired_angle = 0.0
        self.orbit_angle = 0.0
        self.stroke_start_angle = 0.0
        self.regrasp_peak_angle = 0.0
        self.rebound_events = []

    def _set_right_rolling(self, r_close_frac, u):
        f_names = self.r_plan['finger_names']
        cwps = self.r_plan['finger_closed_waypoints']
        owps = self.r_plan['finger_open_waypoints']
        # Reverse waypoint index (1->0) so rolling drives POSITIVE +angle_rad cleanly
        u_eff = 1.0 - float(np.clip(u, 0.0, 1.0))
        a = u_eff * (len(cwps) - 1)
        lo = int(a)
        hi = min(lo + 1, len(cwps) - 1)
        w = a - lo
        q_c = (1.0 - w) * np.array(cwps[lo]) + w * np.array(cwps[hi])
        q_o = (1.0 - w) * np.array(owps[lo]) + w * np.array(owps[hi])
        q_f = q_o + (q_c - q_o) * float(np.clip(r_close_frac, 0.0, 1.0))
        for name, val in zip(f_names, q_f):
            self.target[0, self.indices[name]] = float(val)
        for name, val in self.r_plan.get('unused_fingers', {}).items():
            self.target[0, self.indices[name]] = float(val)
        for name, val in self.r_plan.get('arm_fixed', {}).items():
            self.target[0, self.indices[name]] = float(val)

    def _set_left_relay(self, l_close_frac, l_down_frac):
        frac = float(np.clip(l_close_frac, 0.0, 1.0))
        df = float(np.clip(l_down_frac, 0.0, 1.0))
        for name, cval in self.l_plan['closed'].items():
            oval = self.l_plan['open'][name]
            self.target[0, self.indices[name]] = float(oval + (cval - oval) * frac)
        arm_open = np.array(self.l_plan.get('arm_open', self.l_plan['arm_waypoints'][0]), float)
        arm_hold = np.array(self.l_plan.get('arm_hold', self.l_plan['arm_waypoints'][0]), float)
        arm = arm_open + (arm_hold - arm_open) * df
        for name, val in zip(self.l_plan['arm_names'], arm):
            self.target[0, self.indices[name]] = float(val)

    def command(self, t):
        from pxr import UsdPhysics

        def smooth(x):
            x = float(np.clip(x, 0.0, 1.0))
            return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)

        if not self.collision_enabled and t >= 0.4:
            for path in self.visual_paths:
                UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(True)
            self.collision_enabled = True

        dt_p = t - self.phase_start
        roll_dur = float(self.cfg.get('hand_stroke_duration_s', 2.2))
        r_frac = 0.0
        l_frac = 0.0
        l_down = 0.0
        u = self.u_cur

        if self.phase in ('WAIT','R_CLOSE'):
            r_frac=1.;u=0.
            if t>=1.4:
                self.phase='R_ROLL';self.phase_start=t
                self.stroke_start_angle=self.measured_angle
        elif self.phase == 'R_ROLL':
            r_frac = 1.0; l_frac = 0.0; l_down = 0.0
            u = smooth(dt_p / roll_dur)
            self.u_cur = u
            stroke_cap = float(np.deg2rad(self.cfg.get('hand_stroke_degrees', 32.0)))
            self.desired_angle = self.stroke_start_angle + stroke_cap * u
            done_goal = self.measured_angle >= self.requested_angle - np.deg2rad(0.5)
            done_stroke = (self.measured_angle - self.stroke_start_angle) >= stroke_cap
            if dt_p >= roll_dur + 0.15 or done_goal or done_stroke:
                if self.measured_angle >= self.requested_angle - np.deg2rad(1.0) or self.stroke_index >= 4:
                    self.phase = 'HOLD'; self.phase_start = t
                else:
                    self.phase = 'L_LOWER'; self.phase_start = t
                    self.reset_from_u = self.u_cur
                    self.regrasp_peak_angle = self.measured_angle
        elif self.phase == 'L_LOWER':
            # Right hand holds torquer steady while open left hand lowers into relay position
            r_frac = 1.0; l_frac = 0.0; l_down = smooth(dt_p / 0.5); u = self.reset_from_u
            if dt_p >= 0.6:
                self.phase = 'L_HOLD'; self.phase_start = t
        elif self.phase == 'L_HOLD':
            # Right hand stays pinched while left hand closes gently to lock the torquer
            r_frac = 1.0; l_frac = smooth(dt_p / 0.9); l_down = 1.0; u = self.reset_from_u
            if dt_p >= 1.05:
                self.phase = 'R_OPEN'; self.phase_start = t
        elif self.phase == 'R_OPEN':
            # Left hand firmly holds torquer; right hand opens!
            r_frac = 1.0 - smooth(dt_p / 0.45); l_frac = 1.0; l_down = 1.0; u = self.reset_from_u
            if dt_p >= 0.55:
                self.phase = 'R_RESET'; self.phase_start = t
        elif self.phase == 'R_RESET':
            # Left hand holds torquer against elastic wire rebound while right fingers return to start
            r_frac = 0.0; l_frac = 1.0; l_down = 1.0
            u = self.reset_from_u * (1.0 - smooth(dt_p / 0.65))
            self.u_cur = u
            if dt_p >= 0.75:
                self.u_cur = 0.0; self.phase = 'R_RECLOSE'; self.phase_start = t
        elif self.phase == 'R_RECLOSE':
            # Left hand still holds; right hand pinches again at start of next stroke
            r_frac = smooth(dt_p / 0.55); l_frac = 1.0; l_down = 1.0; u = 0.0
            if dt_p >= 0.7:
                rebound = float(np.rad2deg(self.regrasp_peak_angle - self.measured_angle))
                self.rebound_events.append(dict(stroke=self.stroke_index, peak_deg=float(np.rad2deg(self.regrasp_peak_angle)), after_deg=float(np.rad2deg(self.measured_angle)), rebound_deg=rebound))
                self.phase = 'L_OPEN'; self.phase_start = t
        elif self.phase == 'L_OPEN':
            # Right hand holds firmly; left fingers open first
            r_frac = 1.0; l_frac = 1.0 - smooth(dt_p / 0.4); l_down = 1.0; u = 0.0
            if dt_p >= 0.5:
                self.phase = 'L_LIFT'; self.phase_start = t
        elif self.phase == 'L_LIFT':
            # Open left hand lifts +30mm clear of torquer before right hand rolls
            r_frac = 1.0; l_frac = 0.0; l_down = 1.0 - smooth(dt_p / 0.5); u = 0.0
            if dt_p >= 0.6:
                self.stroke_index += 1
                if self.measured_angle >= self.requested_angle - np.deg2rad(1.0):
                    self.phase = 'HOLD'; self.phase_start = t
                else:
                    self.phase = 'R_ROLL'; self.phase_start = t
                    self.stroke_start_angle = self.measured_angle
        elif self.phase == 'HOLD':
            r_frac = 1.0; l_frac = 0.0; l_down = 0.0; u = self.u_cur

        self.orbit_angle = self.r_plan['angle_rad'] * u
        self._set_right_rolling(r_frac, u)
        self._set_left_relay(l_frac, l_down)
        self.robot.set_joint_position_target(self.target)

    def read_contacts(self, dt):
        contacts, self.contacts = self.contacts, []
        self.samples.append(dict(frame=len(self.samples),hands=self.between,tool=contacts))
        self.between=[]
        imp_r1 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger1' in p for p in x['actors'])), 0.0) / dt
        imp_r2 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger2' in p for p in x['actors'])), 0.0) / dt
        imp_l1 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('left_finger1' in p for p in x['actors'])), 0.0) / dt
        imp_l2 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('left_finger2' in p for p in x['actors'])), 0.0) / dt
        impulse = sum((np.linalg.norm(x['impulse']) for x in contacts), 0.0)
        return dict(
            hand_contact_points=len(contacts),
            hand_contact_impulse_Ns=float(impulse),
            hand_contact_mean_force_N=float(impulse / dt),
            hand_finger1_force_N=float(imp_r1),
            hand_finger2_force_N=float(imp_r2),
            left_finger1_force_N=float(imp_l1),
            left_finger2_force_N=float(imp_l2),
            hand_phase=self.phase,
            hand_stroke=int(self.stroke_index),
            hand_contact_actors=sorted(set(p for c in contacts for p in c['actors'])),
            hand_target_angle_rad=float(self.desired_angle),
            hand_contact_callback_error=self.callback_error,
        )

    def observe(self, t, current, q, wire):
        self.robot_states.append(self.robot.data.body_link_pose_w.torch[0].cpu().numpy().copy())
        values = self.read_contacts(1.0 / self.cfg['control_hz'])
        if t >= 1.3 and self.reference is None:
            index = int(np.argmin(np.linalg.norm(q[:, :3] - 1000*current[:3], axis=1)))
            self.reference = (np.asarray(current).copy(), q.copy(), index)
        values.update(tool_rotation_from_hold_rad=0.0, wire_clamp_spin_rad=0.0, wire_tip_spin_rad=0.0)
        if self.reference is not None:
            pose, initial, index = self.reference
            spin = material_spin(initial[:, 3:], q[:, 3:])
            tool = Rotation.from_quat(current[3:]) * Rotation.from_quat(pose[3:]).inv()
            raw = float(material_spin(pose[None,3:], np.asarray(current)[None,3:])[0])
            if self.prev_raw_angle is None:
                self.unwrapped_angle = raw
            else:
                delta = (raw - self.prev_raw_angle + np.pi) % (2.0 * np.pi) - np.pi
                self.unwrapped_angle += delta
            self.prev_raw_angle = raw
            values.update(
                tool_rotation_from_hold_rad=float(self.unwrapped_angle),
                wire_clamp_spin_rad=float(spin[index]),
                wire_tip_spin_rad=float(spin[-1]),
                wire_spin_element=index,
            )
            self.measured_angle = values['tool_rotation_from_hold_rad']
            self.distal = float(spin[-1])
        values['hand_orbit_angle_rad'] = self.orbit_angle
        active = [self.indices[n] for n in set(self.r_plan['joint_names'] + self.l_plan['joint_names'])]
        error = self.robot.data.joint_pos.torch[0, active] - self.target[0, active]
        values['hand_joint_tracking_max_rad'] = float(error.abs().max())
        self.rows.append(dict(time_s=t, **values))
        if len(self.rows)%25==0:
            print(
                f"BIMANUAL_STATUS t={t:5.2f} phase={self.phase:9s} stroke={self.stroke_index} "
                f"tool={np.rad2deg(values['tool_rotation_from_hold_rad']):+6.2f}deg "
                f"clamp={np.rad2deg(values['wire_clamp_spin_rad']):+6.2f}deg "
                f"tip={np.rad2deg(values['wire_tip_spin_rad']):+6.2f}deg "
                f"R=({values['hand_finger1_force_N']:.2f},{values['hand_finger2_force_N']:.2f})N "
                f"L=({values['left_finger1_force_N']:.2f},{values['left_finger2_force_N']:.2f})N",
                flush=True,
            )
        return values

    def finish(self, wire, trace):
        from pxr import UsdPhysics
        import newton

        settled = [r for r in self.rows if r.get('hand_phase') == 'HOLD'] or self.rows[-max(10, int(self.cfg['control_hz'])):]
        rolling = [r for r in self.rows if r.get('hand_phase') == 'R_ROLL']
        relaying = [r for r in self.rows if r.get('hand_phase') in ('R_OPEN', 'R_RESET', 'R_RECLOSE')]

        tool = float(np.median([r['tool_rotation_from_hold_rad'] for r in settled])) if settled else 0.0
        near = float(np.median([r['wire_clamp_spin_rad'] for r in settled])) if settled else 0.0
        distal = float(np.median([r['wire_tip_spin_rad'] for r in settled])) if settled else 0.0

        r_both = sum(
            all(any(f'right_finger{i}_tip_link' in p for p in r['hand_contact_actors']) for i in (1, 2))
            for r in rolling
        ) / max(1, len(rolling))
        l_relay = sum(
            any('wujihand_left' in p for p in r['hand_contact_actors'])
            for r in relaying
        ) / max(1, len(relaying)) if relaying else 0.0

        motor = UsdPhysics.DriveAPI(self.stage.GetPrimAtPath('/IdealBench/Fixture'), 'rotX')
        zero_damping_and_motor = all(
            motor.GetPrim().GetAttribute('drive:rotX:physics:' + n).Get() == 0.0
            for n in ('stiffness', 'damping', 'maxForce')
        )

        moving = [r for r in self.rows if r['time_s'] >= 1.3]
        err = np.asarray([r['wire_clamp_spin_rad'] - r['tool_rotation_from_hold_rad'] for r in moving])
        herr = np.asarray([r['wire_clamp_spin_rad'] - r['tool_rotation_from_hold_rad'] for r in settled])
        max_slip = float(np.max(np.abs(err))) if len(err) else 1.0
        hold_drift = float(np.ptp(herr)) if len(herr) > 1 else 1.0
        max_rebound = float(max((e['rebound_deg'] for e in self.rebound_events), default=0.0))

        checks = dict(
            finite_state=all(r['finite'] for r in trace),
            no_ideal_wire_attachment=wire.bound is None and not wire.events,
            all_rod_bodies_dynamic=bool(np.all(wire.r.model.body_flags.numpy()[wire.ids] == int(newton.BodyFlags.DYNAMIC))),
            tool_motor_and_damping_strictly_zero=zero_damping_and_motor,
            right_hand_contact_over_80pct=r_both >= 0.8,
            left_hand_relay_contact_over_80pct=(l_relay >= 0.8) if relaying else True,
            contact_reporting_valid=self.callback_error is None,
            tool_tracks_rotation=abs(tool - self.requested_angle) < np.deg2rad(6.0),
            clamp_tracks_tool_within_0_2deg=max_slip <= np.deg2rad(0.2),
            closed_clamp_creep_within_0_05deg=hold_drift <= np.deg2rad(0.05),
            contact_buffers_valid=not bool(wire.contact_exchange.latest_stats[4]),
        )
        checks = {k: bool(v) for k, v in checks.items()}
        result = dict(
            passed=all(checks.values()),
            requested_rotation_deg=float(np.rad2deg(self.requested_angle)),
            tool_rotation_deg=float(np.rad2deg(tool)),
            wire_clamp_spin_deg=float(np.rad2deg(near)),
            wire_tip_spin_deg=float(np.rad2deg(distal)),
            max_clamp_slip_deg=float(np.rad2deg(max_slip)),
            hold_drift_deg=float(np.rad2deg(hold_drift)),
            right_opposed_contact_fraction=r_both,
            left_relay_contact_fraction=l_relay,
            rebound_events=self.rebound_events,
            max_rebound_deg=max_rebound,
            bearing_damping_Nm_s=0.0,
            wire_attachment=False,
            checks=checks,
        )
        import gzip
        with gzip.open(self.out/'contacts.jsonl.gz','wt') as stream:
            for sample in self.samples:print(json.dumps(sample),file=stream)
        (self.out / 'hand_bimanual_metrics.json').write_text(json.dumps(result, indent=2))
        if self.robot_states:
            np.savez_compressed(
                self.out / 'robot_states.npz',
                time_s=np.asarray([r['time_s'] for r in self.rows], float),
                poses_m_xyzw=np.asarray(self.robot_states, np.float32),
            )
        return result
