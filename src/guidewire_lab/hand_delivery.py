"""Contact-driven right-hand axial delivery; no axial fixture motor or wire latch.

Supports two fixture modes:
  - Mode A (free_torquer=False): passive frictionless rail (transX & rotX drives = 0).
  - Mode B (free_torquer=True):  fixture joint completely disabled (6-DoF free torquer).
"""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .hand_rotation import JointTree


def make_push_plan(stage, advance_m=0.10, steps=41, base_plan_path='configs/hand_cap_contact_plans/body.json', side='right'):
    """Solve collision-free 7-DoF arm waypoints translating +Y by advance_m."""
    from .assets import ROOT
    from pxr import Usd, UsdGeom

    tree = JointTree(stage)
    body = json.loads((ROOT / base_plan_path).read_text(encoding='utf-8'))
    arm_names = list(body['arm_names'])
    closed = dict(body['closed'])
    opened = dict(body['open'])
    root = '/marvin/wujihand' if side == 'right' else '/marvin/wujihand_left'
    palm = f'{root}/{side}_palm_link'
    table = stage.GetPrimAtPath('/Table/Top')
    floor_z = float(
        UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'])
        .ComputeWorldBound(table)
        .ComputeAlignedRange()
        .GetMax()[2]
    )

    arm0 = body.get('arm_hold', body['arm_waypoints'][0])
    start_vals = {**tree.initial, **closed, **dict(zip(arm_names, arm0))}
    start_palm = tree.forward(start_vals, [palm])[0]
    arm_bounds = np.array([tree.limits[n] for n in arm_names]).T
    check_links = [p for p in tree.world if p.startswith(root + '/') and 'link' in p]

    waypoints = []
    last = np.array(arm0, dtype=float)
    max_pos_err = 0.0
    max_rot_err = 0.0
    min_z_clear = 1e9
    for dy in np.linspace(0.0, float(advance_m), int(steps)):
        goal = start_palm.copy()
        goal[1, 3] += float(dy)

        def err(q):
            vals = {**start_vals, **dict(zip(arm_names, q))}
            p = tree.forward(vals, [palm])[0]
            return np.r_[
                1000.0 * (p[:3, 3] - goal[:3, 3]),
                30.0 * (Rotation.from_matrix(p[:3, :3]) * Rotation.from_matrix(goal[:3, :3]).inv()).as_rotvec(),
                0.01 * (q - last),
            ]

        res = least_squares(err, last, bounds=arm_bounds, max_nfev=120, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        vals = {**start_vals, **dict(zip(arm_names, res.x))}
        poses = tree.forward(vals, [palm] + check_links)
        pe = float(np.linalg.norm(poses[0][:3, 3] - goal[:3, 3]))
        re = float((Rotation.from_matrix(poses[0][:3, :3]) * Rotation.from_matrix(goal[:3, :3]).inv()).magnitude())
        zc = min(m[2, 3] for m in poses[1:]) - floor_z
        if pe > 0.001 or re > 0.02:
            raise RuntimeError(f'Push arm IK missed target at dy={dy:.4f} m: pos={pe:.4f} m, rot={re:.4f} rad')
        max_pos_err = max(max_pos_err, pe)
        max_rot_err = max(max_rot_err, re)
        min_z_clear = min(min_z_clear, zc)
        waypoints.append(res.x.tolist())
        last = res.x

    return dict(
        joint_names=list(body['joint_names']),
        closed=closed,
        open=opened,
        arm_names=arm_names,
        arm_waypoints=waypoints,
        advance_m=float(advance_m),
        max_pos_error_m=max_pos_err,
        max_rot_error_rad=max_rot_err,
        min_table_clearance_m=min_z_clear,
        tip_paths=list(body.get('tip_paths', [])),
    )


class HandDelivery:
    """Right-hand contact-driven axial delivery controller (Mode A: passive rail, Mode B: 6-DoF free)."""

    def __init__(self, stage, cfg, out, visual_paths):
        from pxr import UsdPhysics, UsdShade, PhysxSchema, UsdGeom, Gf

        self.cfg = cfg
        self.out = out
        self.stage = stage
        self.visual_paths = visual_paths[:1]
        self.free_torquer = bool(cfg.get('free_torquer', False))
        self.start_closed = bool(cfg.get('start_closed', self.free_torquer))
        self.requested_advance_m = float(cfg.get('hand_delivery_advance_m', 0.10))
        self.collision_enabled = False
        self.reference = None
        self.rows = []

        self.plan = make_push_plan(
            stage,
            advance_m=self.requested_advance_m,
            steps=41,
            base_plan_path=cfg.get('hand_plan_path', 'configs/hand_cap_contact_plans/body.json'),
            side='right',
        )
        self.bimanual = bool(cfg.get('bimanual_delivery', False))
        self.l_plan = (
            make_push_plan(
                stage,
                advance_m=self.requested_advance_m,
                steps=41,
                base_plan_path=cfg.get('left_relay_plan_path', 'configs/hand_cap_contact_plans/left_relay_hold.json'),
                side='left',
            )
            if self.bimanual else None
        )
        (out / 'hand_plan.json').write_text(json.dumps(dict(right=self.plan, left=self.l_plan) if self.bimanual else self.plan, indent=2))

        init_pose_map = dict(self.plan['closed'] if self.start_closed else self.plan['open'])
        if self.l_plan is not None:
            init_pose_map.update(self.l_plan['closed'] if self.start_closed else self.l_plan['open'])
        for p in stage.Traverse():
            if p.GetName() in init_pose_map and p.IsA(UsdPhysics.RevoluteJoint):
                p.GetAttribute('state:angular:physics:position').Set(float(np.rad2deg(init_pose_map[p.GetName()])))

        tree = JointTree(stage)
        values = {**tree.initial, **init_pose_map}
        match_keys = ('/Base_R', '/marvin/wujihand/', '/Base_L', '/marvin/wujihand_left/') if self.bimanual else ('/Base_R', '/marvin/wujihand/')
        bodies = [
            p for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) in tree.world
            and any(k in str(p.GetPath()) for k in match_keys)
        ]
        poses = tree.forward(values, [str(p.GetPath()) for p in bodies])
        for p, pose in zip(bodies, poses):
            xf = UsdGeom.Xformable(p)
            xf.MakeMatrixXform().Set(Gf.Matrix4d(*pose.T.ravel().tolist()))
            xf.SetResetXformStack(True)

        material = UsdShade.Material.Define(stage, '/IdealBench/HandToolMaterial')
        m = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        mu = float(cfg.get('hand_tool_mu', 0.85))
        m.CreateStaticFrictionAttr(mu)
        m.CreateDynamicFrictionAttr(mu)
        m.CreateRestitutionAttr(0.0)

        for path in self.visual_paths:
            p = stage.GetPrimAtPath(path)
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(bool(self.start_closed))
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
            c = PhysxSchema.PhysxCollisionAPI.Apply(p)
            c.CreateContactOffsetAttr(0.00015)
            c.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose='physics')
        self.collision_enabled = bool(self.start_closed)

        for p in stage.Traverse():
            sp = str(p.GetPath())
            if (sp.startswith('/marvin/wujihand/') or (self.bimanual and sp.startswith('/marvin/wujihand_left/'))) and p.HasAPI(UsdPhysics.CollisionAPI):
                c = PhysxSchema.PhysxCollisionAPI.Apply(p)
                c.CreateContactOffsetAttr(0.00015)
                c.CreateRestOffsetAttr(0.0)
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose='physics')

        # Configure /IdealBench/Fixture: zero axial/rotational drives in Mode A, or disable joint completely in Mode B.
        joint_prim = stage.GetPrimAtPath('/IdealBench/Fixture')
        for axis in ('transX', 'rotX'):
            drv = UsdPhysics.DriveAPI(joint_prim, axis)
            drv.GetStiffnessAttr().Set(0.0)
            drv.GetDampingAttr().Set(0.0)
            drv.GetMaxForceAttr().Set(0.0)
            drv.CreateTargetVelocityAttr(0.0)
        if self.free_torquer:
            UsdPhysics.Joint(joint_prim).CreateJointEnabledAttr(False)

        body = stage.GetPrimAtPath('/IdealBench/Torquer')
        body_api = PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        body_api.CreateSolverPositionIterationCountAttr(32)
        body_api.CreateSolverVelocityIterationCountAttr(8)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)

        self.contacts = []
        self.touch_rows = []
        self.callback_error = None
        import omni.physx
        from pxr import PhysicsSchemaTools

        def on_contact(headers, data):
            try:
                for h in headers:
                    paths = [str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0, h.actor1)]
                    if not any('/IdealBench/Torquer' == p for p in paths):
                        continue
                    if not any('/marvin/wujihand/' in p for p in paths):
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
        self.phase = 'SETTLE' if self.start_closed else 'WAIT'
        self.u_cur = 0.0
        self.measured_feed_m = 0.0

    def command(self, t):
        from pxr import UsdPhysics

        def smooth(x):
            x = float(np.clip(x, 0.0, 1.0))
            return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)

        if not self.collision_enabled and t >= 0.5:
            for path in self.visual_paths:
                UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(True)
            self.collision_enabled = True

        push_start = float(self.cfg.get('hand_push_start_s', 1.0 if self.start_closed else 2.5))
        push_end = float(self.cfg.get('hand_push_end_s', push_start + 7.0))

        if self.start_closed:
            fraction = 1.0
            if t < push_start:
                self.phase = 'SETTLE'
                u = 0.0
            elif t < push_end:
                self.phase = 'PUSH'
                u = smooth((t - push_start) / max(push_end - push_start, 1e-6))
            else:
                self.phase = 'HOLD'
                u = 1.0
        else:
            if t < 0.7:
                self.phase = 'WAIT'
                fraction = 0.0
                u = 0.0
            elif t < push_start:
                self.phase = 'CLOSE'
                fraction = smooth((t - 0.7) / max(push_start - 0.7 - 0.3, 1e-6))
                u = 0.0
            elif t < push_end:
                self.phase = 'PUSH'
                fraction = 1.0
                u = smooth((t - push_start) / max(push_end - push_start, 1e-6))
            else:
                self.phase = 'HOLD'
                fraction = 1.0
                u = 1.0

        self.u_cur = u
        for name, value in self.plan['closed'].items():
            opened = self.plan['open'][name]
            self.target[0, self.indices[name]] = opened + (value - opened) * fraction

        wps = self.plan['arm_waypoints']
        a = u * (len(wps) - 1)
        lo = int(a)
        hi = min(lo + 1, len(wps) - 1)
        arm = (1.0 - (a - lo)) * np.array(wps[lo]) + (a - lo) * np.array(wps[hi])
        for name, value in zip(self.plan['arm_names'], arm):
            self.target[0, self.indices[name]] = float(value)
        if self.l_plan is not None:
            for name, value in self.l_plan['closed'].items():
                opened = self.l_plan['open'][name]
                self.target[0, self.indices[name]] = opened + (value - opened) * fraction
            lwps = self.l_plan['arm_waypoints']
            la = u * (len(lwps) - 1)
            llo = int(la)
            lhi = min(llo + 1, len(lwps) - 1)
            larm = (1.0 - (la - llo)) * np.array(lwps[llo]) + (la - llo) * np.array(lwps[lhi])
            for name, value in zip(self.l_plan['arm_names'], larm):
                self.target[0, self.indices[name]] = float(value)
        self.robot.set_joint_position_target(self.target)

    def read_contacts(self, dt):
        contacts, self.contacts = self.contacts, []
        impulse = sum((np.linalg.norm(x['impulse']) for x in contacts), 0.0)
        f1 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger1' in p for p in x['actors'])), 0.0) / dt
        f2 = sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger2' in p for p in x['actors'])), 0.0) / dt
        return dict(
            hand_contact_points=len(contacts),
            hand_contact_impulse_Ns=float(impulse),
            hand_contact_mean_force_N=float(impulse / dt),
            hand_finger1_force_N=float(f1),
            hand_finger2_force_N=float(f2),
            hand_phase=self.phase,
            hand_stroke=0,
            hand_contact_actors=sorted(set(p for c in contacts for p in c['actors'])),
            hand_contact_callback_error=self.callback_error,
        )

    def observe(self, t, current, q, wire):
        self.robot_states.append(self.robot.data.body_link_pose_w.torch[0].cpu().numpy().copy())
        if self.cfg.get('contact_1b'):
            for c in self.contacts:
                a,b = c['actors']
                self.touch_rows.append((t, (b if a == '/IdealBench/Torquer' else a).split('/')[-1], *c['position'], *c['normal'], *c['impulse']))
        values = self.read_contacts(1.0 / self.cfg['control_hz'])
        ref_t = float(self.cfg.get('hand_push_start_s', 1.0 if self.start_closed else 2.5))
        if t >= ref_t and self.reference is None:
            index = int(np.argmin(np.linalg.norm(q[:, :3] - np.asarray(current[:3]) * 1000.0, axis=1)))
            self.reference = (np.asarray(current).copy(), q.copy(), index)
        values.update(
            tool_feed_from_start_m=0.0,
            tool_radial_drift_m=0.0,
            tool_tilt_deg=0.0,
            wire_clamp_feed_m=0.0,
            wire_tip_axial_feed_m=0.0,
            wire_tip_3d_disp_m=0.0,
            tool_rotation_from_hold_rad=0.0,
            wire_clamp_spin_rad=0.0,
            wire_tip_spin_rad=0.0,
        )
        if self.reference is not None:
            pose0, q0, idx = self.reference
            d_tool = np.asarray(current[:3]) - pose0[:3]
            tool_rot = Rotation.from_quat(current[3:]) * Rotation.from_quat(pose0[3:]).inv()
            axis_now = Rotation.from_quat(current[3:]).apply([0.0, 0.0, 1.0])
            axis_ref = Rotation.from_quat(pose0[3:]).apply([0.0, 0.0, 1.0])
            tilt = float(np.rad2deg(np.arccos(np.clip(np.dot(axis_now, axis_ref), -1.0, 1.0))))
            self.measured_feed_m = float(d_tool[2])
            values.update(
                tool_feed_from_start_m=float(d_tool[2]),
                tool_radial_drift_m=float(np.linalg.norm(d_tool[:2])),
                tool_tilt_deg=tilt,
                wire_clamp_feed_m=float((q[idx, 2] - q0[idx, 2]) / 1000.0),
                wire_tip_axial_feed_m=float((q[-1, 2] - q0[-1, 2]) / 1000.0),
                wire_tip_3d_disp_m=float(np.linalg.norm((q[-1, :3] - q0[-1, :3]) / 1000.0)),
                tool_rotation_from_hold_rad=float(tool_rot.as_rotvec()[2]),
                wire_spin_element=idx,
            )
        active = [self.indices[n] for n in self.plan['joint_names']]
        error = self.robot.data.joint_pos.torch[0, active] - self.target[0, active]
        values['hand_joint_tracking_max_rad'] = float(error.abs().max())
        self.rows.append(dict(time_s=t, **values))
        if abs(t - round(t)) < 0.5 / self.cfg['control_hz']:
            print(
                f"HAND_DELIV_STATUS t={t:.2f} phase={self.phase} "
                f"tool_feed={values['tool_feed_from_start_m']*1000:+.1f}mm "
                f"clamp_feed={values['wire_clamp_feed_m']*1000:+.1f}mm "
                f"tip_z={values['wire_tip_axial_feed_m']*1000:+.1f}mm "
                f"tip_3d={values['wire_tip_3d_disp_m']*1000:+.1f}mm "
                f"drift={values['tool_radial_drift_m']*1000:.2f}mm tilt={values['tool_tilt_deg']:.2f}deg "
                f"f_tot={values['hand_contact_mean_force_N']:.2f}N (f1={values['hand_finger1_force_N']:.2f}, f2={values['hand_finger2_force_N']:.2f})",
                flush=True,
            )
        return values

    def finish(self, wire, trace):
        from pxr import UsdPhysics
        import newton

        if self.cfg.get('contact_1b'):
            arr = np.array(self.touch_rows, dtype=[('time_s','f8'),('link','U42')]+[(k,'f4') for k in 'x y z nx ny nz jx jy jz'.split()])
            np.savez_compressed(self.out/'tool_touch.npz', contacts=arr)
        pushing = [r for r in self.rows if r.get('hand_phase') == 'PUSH']
        settled = [r for r in self.rows if r.get('hand_phase') == 'HOLD'] or self.rows[-10:]
        tool_feed = float(np.median([r['tool_feed_from_start_m'] for r in settled])) if settled else 0.0
        clamp_feed = float(np.median([r['wire_clamp_feed_m'] for r in settled])) if settled else 0.0
        tip_axial = float(np.median([r['wire_tip_axial_feed_m'] for r in settled])) if settled else 0.0
        tip_3d = float(np.median([r['wire_tip_3d_disp_m'] for r in settled])) if settled else 0.0
        max_drift = float(max((r['tool_radial_drift_m'] for r in self.rows), default=0.0))
        max_tilt = float(max((r['tool_tilt_deg'] for r in self.rows), default=0.0))
        both = sum(
            all(any(f'right_finger{i}_tip_link' in p for p in r['hand_contact_actors']) for i in (1, 2))
            for r in pushing
        ) / max(1, len(pushing))

        joint_prim = self.stage.GetPrimAtPath('/IdealBench/Fixture')
        if self.free_torquer:
            fixture_ok = not bool(UsdPhysics.Joint(joint_prim).GetJointEnabledAttr().Get())
        else:
            fixture_ok = all(
                joint_prim.GetAttribute(f'drive:{ax}:physics:{k}').Get() == 0.0
                for ax in ('transX', 'rotX')
                for k in ('stiffness', 'damping', 'maxForce')
            )

        checks = dict(
            finite_state=all(r['finite'] for r in trace),
            no_ideal_wire_attachment=wire.bound is None and not wire.events,
            all_rod_bodies_dynamic=bool(np.all(wire.r.model.body_flags.numpy()[wire.ids] == int(newton.BodyFlags.DYNAMIC))),
            fixture_motors_disabled=fixture_ok,
            hand_contact_recorded=any(r['hand_contact_points'] > 0 for r in pushing),
            opposed_fingertip_contact_over_80pct=both >= 0.8,
            contact_reporting_valid=self.callback_error is None,
            tool_advances_within_10mm=abs(tool_feed - self.requested_advance_m) <= 0.010,
            clamp_tracks_tool_within_3mm=abs(clamp_feed - tool_feed) <= 0.003,
            tip_advances_in_vessel=tip_3d >= 0.050,
            contact_buffers_valid=not bool(wire.contact_exchange.latest_stats[4]),
        )
        checks = {k: bool(v) for k, v in checks.items()}
        result = dict(
            passed=all(checks.values()),
            free_torquer=self.free_torquer,
            requested_advance_m=self.requested_advance_m,
            tool_feed_m=tool_feed,
            wire_clamp_feed_m=clamp_feed,
            wire_tip_axial_feed_m=tip_axial,
            wire_tip_3d_disp_m=tip_3d,
            max_tool_radial_drift_m=max_drift,
            max_tool_tilt_deg=max_tilt,
            opposed_fingertip_contact_fraction=both,
            mean_push_contact_force_N=float(np.mean([r['hand_contact_mean_force_N'] for r in pushing])) if pushing else 0.0,
            hand_tool_friction=float(self.cfg.get('hand_tool_mu', 0.85)),
            wire_attachment=False,
            checks=checks,
        )
        (self.out / 'hand_delivery_metrics.json').write_text(json.dumps(result, indent=2))
        if self.robot_states:
            np.savez_compressed(
                self.out / 'robot_states.npz',
                time_s=np.asarray([r['time_s'] for r in self.rows], float),
                poses_m_xyzw=np.asarray(self.robot_states, np.float32),
            )
        return result
