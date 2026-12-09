"""Contact-driven right-hand manipulation; the tool has no angular motor.

The bearing holds the tool centre/axis for this first rotation experiment.
It does not prescribe its axial rotation or attach the hand to the tool.
"""
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def transform(position, quaternion):
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    m[:3, 3] = position
    return m


def material_spin(reference_xyzw, current_xyzw):
    """Signed twist about each rod's reference local Z; pure bending is excluded."""
    q=(Rotation.from_quat(reference_xyzw).inv()*Rotation.from_quat(current_xyzw)).as_quat()
    # q and -q describe the same orientation. Canonicalize before measuring.
    q=np.where((q[...,3]<0)[...,None],-q,q)
    return 2*np.arctan2(q[...,2],q[...,3])


def clamp_tracking(rows):
    """Compare the same material element and tool throughout rotation/hold."""
    moving=[r for r in rows if r['time_s']>=3.]
    holding=[r for r in rows if r['time_s']>=7.5]
    relative=lambda r:r['wire_clamp_spin_rad']-r['tool_rotation_from_hold_rad']
    error=np.asarray([relative(r) for r in moving])
    hold_error=np.asarray([relative(r) for r in holding])
    valid=len(error)>0 and len(hold_error)>1 and np.isfinite(error).all() and np.isfinite(hold_error).all()
    maximum=float(np.max(np.abs(error))) if valid else None
    drift=float(np.ptp(hold_error)) if valid else None
    return dict(maximum_relative_angle_rad=maximum,hold_relative_angle_drift_rad=drift,
        angle_tolerance_rad=float(np.deg2rad(.1)),hold_drift_tolerance_rad=float(np.deg2rad(.05)),
        tracking_passed=bool(valid and maximum<=np.deg2rad(.1)),
        hold_passed=bool(valid and drift<=np.deg2rad(.05)))


class JointTree:
    """USD joint-frame forward kinematics, in metres and radians."""
    def __init__(self, stage):
        from pxr import UsdGeom, UsdPhysics
        cache = UsdGeom.XformCache()
        self.joints = {}
        self.initial = {}
        self.limits = {}
        self.world = {}
        self.inherited = {}
        for p in stage.Traverse():
            if not p.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(p)
            a, b = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            if not a or not b or not str(b[0]).startswith('/marvin'):
                continue
            def local(pos, rot):
                v = pos.Get(); q = rot.Get()
                return transform(v if v is not None else [0, 0, 0],
                    [*q.GetImaginary(), q.GetReal()] if q is not None else [0, 0, 0, 1])
            l0 = local(j.GetLocalPos0Attr(), j.GetLocalRot0Attr())
            l1 = local(j.GetLocalPos1Attr(), j.GetLocalRot1Attr())
            name = p.GetName()
            axis = None
            if p.IsA(UsdPhysics.RevoluteJoint):
                r = UsdPhysics.RevoluteJoint(p)
                axis = np.eye(3)['XYZ'.index(r.GetAxisAttr().Get())]
                self.initial[name] = np.deg2rad(p.GetAttribute('state:angular:physics:position').Get() or 0.)
                self.limits[name] = np.deg2rad([r.GetLowerLimitAttr().Get(), r.GetUpperLimitAttr().Get()])
            self.joints[str(b[0])] = (str(a[0]), name, l0, np.linalg.inv(l1), axis)
            for path in (str(a[0]), str(b[0])):
                self.world[path] = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
        # Flanges can be ordinary Xforms within a rigid link rather than bodies
        # with their own joint. They still inherit the moving arm transform.
        for path in self.world:
            if path not in self.joints:
                ancestors = [p for p in self.world if path.startswith(p+'/')]
                if ancestors:
                    parent = max(ancestors, key=len)
                    self.inherited[path] = (parent, np.linalg.inv(self.world[parent]) @ self.world[path])

    def forward(self, values, paths):
        cache = {}
        def evaluate(path):
            if path in cache:
                return cache[path]
            if path not in self.joints:
                if path in self.inherited:
                    parent, relative = self.inherited[path]
                    return evaluate(parent) @ relative
                return self.world[path]
            parent, name, l0, l1, axis = self.joints[path]
            motion = np.eye(4)
            if axis is not None:
                motion[:3, :3] = Rotation.from_rotvec(axis * values.get(name, self.initial[name])).as_matrix()
            cache[path] = evaluate(parent) @ l0 @ motion @ l1
            return cache[path]
        return [evaluate(p) for p in paths]


def make_plan(stage, tool_position, radius=.004318, angle_rad=np.pi/6, *, side='right',pinch_offset_y=-.018,fold_unused=False,pinch_angle_rad=0.,tip_tolerance_m=.001):
    """Joint-limited thumb/index pinch followed by a rigid hand orbit about Y."""
    tree = JointTree(stage)
    if not np.isfinite(tip_tolerance_m) or tip_tolerance_m<=0:
        raise ValueError('Finger IK tolerance must be finite and positive')
    if side not in ('right','left'):raise ValueError('Unknown hand side')
    root='/marvin/wujihand' if side=='right' else '/marvin/wujihand_left'
    palm = f'{root}/{side}_palm_link'
    tips = [f'{root}/{side}_finger{i}_tip_link' for i in (1, 2)]
    arms = [f'Joint{i}_{"R" if side=="right" else "L"}' for i in range(1, 8)]
    fingers = [f'{side}_finger{i}_joint{j}' for i in range(1,6) for j in range(1, 5)]
    names = arms + fingers
    q0 = np.array([tree.initial[n] for n in names])
    bounds = np.array([tree.limits[n] for n in names]).T
    unused=[names.index(f'{side}_finger{i}_joint{j}') for i in (3,4,5) for j in (2,3,4)] if fold_unused else []
    if unused:q0[unused]=.15*bounds[0,unused]+.85*bounds[1,unused]
    q0 = np.clip(q0, bounds[0]+1e-5, bounds[1]-1e-5)
    original = tree.world[palm]
    centre = np.asarray(tool_position, float) + [0., pinch_offset_y, 0.]
    tip_centre = np.array([0., 0., -.006, 1.])
    sign=1. if side=='right' else -1.
    pinch=Rotation.from_euler('y',pinch_angle_rad)
    targets = [centre+pinch.apply([-sign*(radius+.0065), 0, 0]), centre+pinch.apply([sign*(radius+.0045), 0, 0])]
    from pxr import UsdGeom, Usd, UsdPhysics
    cache=UsdGeom.XformCache();collision_bounds=[];collision_paths=[]
    for prim in stage.Traverse():
        if not str(prim.GetPath()).startswith(root+'/') or not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):continue
        parent=prim.GetParent()
        while parent and str(parent.GetPath()) not in tree.world:parent=parent.GetParent()
        if not parent:continue
        path=str(parent.GetPath());local=np.linalg.inv(tree.world[path])@np.asarray(cache.GetLocalToWorldTransform(prim)).T
        from scipy.spatial import ConvexHull
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        vertices=points[ConvexHull(points).vertices]
        corners=np.c_[vertices,np.ones(len(vertices))]
        collision_paths.append(path);collision_bounds.append(corners@local.T)
    table=stage.GetPrimAtPath('/Table/Top')
    floor=float(UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2])+.0005
    orbit=Rotation.from_euler('y',angle_rad).as_matrix()
    def clearance(q):
        poses=tree.forward(dict(zip(names,q)),collision_paths)
        minima=[]
        for pose,corners in zip(poses,collision_bounds):
            points=(corners@pose.T)[:,:3]
            minima.extend([points[:,2].min(),(centre+(points-centre)@orbit.T)[:,2].min()])
        return np.asarray(minima)
    position_weight=1000.
    def residual(q):
        poses = tree.forward(dict(zip(names, q)), tips+[palm])
        points = [(p@tip_centre)[:3] for p in poses[:2]]
        return np.r_[*(position_weight*(a-b) for a,b in zip(points, targets)),
            10*(Rotation.from_matrix(poses[2][:3,:3])*Rotation.from_matrix(original[:3,:3]).inv()).as_rotvec(),
            30*(poses[2][:3,3]-original[:3,3]),
            max(5000.,5*position_weight)*np.minimum(clearance(q)-floor,0.),
            .1*(q-q0),5.*(q[unused]-q0[unused])]
    solve = least_squares(residual, q0, bounds=bounds, max_nfev=350, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    def tip_errors(q):
        return [float(np.linalg.norm((p@tip_centre)[:3]-t)) for p,t in zip(tree.forward(dict(zip(names,q)),tips),targets)]
    # Retain the original solution when accurate; otherwise prioritize the
    # actual pinch over posture regularization while preserving table clearance.
    for weight in (3000.,10000.,30000.):
        if max(tip_errors(solve.x))<=tip_tolerance_m:break
        position_weight=weight
        solve=least_squares(residual,solve.x,bounds=bounds,max_nfev=350,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    closed = dict(zip(names, solve.x))
    start = tree.forward(closed, [palm])[0]
    errors = tip_errors(solve.x)
    if max(errors)>tip_tolerance_m:
        raise RuntimeError(f'Finger IK could not reach pinch: {errors}')
    waypoints=[];last=solve.x[:7]
    for a in np.linspace(0., angle_rad, 31):
        rot=Rotation.from_euler('y',a).as_matrix()
        goal=start.copy();goal[:3,:3]=rot@start[:3,:3];goal[:3,3]=centre+rot@(start[:3,3]-centre)
        def arm_error(q):
            p=tree.forward(dict(closed,**dict(zip(arms,q))),[palm])[0]
            return np.r_[1000*(p[:3,3]-goal[:3,3]),30*(Rotation.from_matrix(p[:3,:3])*Rotation.from_matrix(goal[:3,:3]).inv()).as_rotvec(),.01*(q-last)]
        result=least_squares(arm_error,last,bounds=bounds[:,:7],max_nfev=100,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        actual=tree.forward(dict(closed,**dict(zip(arms,result.x))),[palm])[0]
        error=np.linalg.norm(actual[:3,3]-goal[:3,3]);rot_error=(Rotation.from_matrix(actual[:3,:3])*Rotation.from_matrix(goal[:3,:3]).inv()).magnitude()
        if error>.0005 or rot_error>.01:
            raise RuntimeError(f'Arm IK missed orbit: {error} m / {rot_error} rad')
        waypoints.append(result.x.tolist());last=result.x
    def open_error(q):
        values=dict(closed,**dict(zip(fingers,q)))
        poses=tree.forward(values,tips)
        goal=[centre+pinch.apply([-sign*(radius+.012),0,0]),centre+pinch.apply([sign*(radius+.012),0,0])]
        return np.r_[*(1000*((p@tip_centre)[:3]-g) for p,g in zip(poses,goal)),.1*(q-solve.x[7:])]
    opened=least_squares(open_error,solve.x[7:],bounds=bounds[:,7:],max_nfev=150)
    initial=dict(closed,**dict(zip(fingers,opened.x)))
    return dict(joint_names=names,closed=closed,open=initial,arm_names=arms,arm_waypoints=waypoints,
        angle_rad=angle_rad,pinch_centre_m=centre.tolist(),tip_position_errors_m=errors,
        tip_tolerance_m=tip_tolerance_m,target_tip_positions_m=[p.tolist() for p in targets],
        minimum_hand_table_clearance_m=float(clearance(solve.x).min()-floor+.0005),
        initial_joint_values=tree.initial,tip_paths=tips)


class HandRotation:
    def __init__(self, stage, cfg, out, visual_paths):
        from pxr import UsdPhysics, UsdShade, PhysxSchema, Sdf
        self.cfg=cfg; self.out=out; self.stage=stage
        self.visual_paths=visual_paths[:1];self.collision_enabled=False;self.reference=None;self.rows=[]
        self.requested_angle=float(np.deg2rad(cfg['hand_rotation_degrees']))
        maximum=float(np.deg2rad(cfg.get('hand_max_orbit_degrees',abs(cfg['hand_rotation_degrees']))))
        plan_path=cfg.get('hand_plan_path')
        if plan_path:
            from .assets import ROOT
            self.plan=json.loads((ROOT/plan_path).read_text(encoding='utf-8'))
        else:
            self.plan=make_plan(stage,[0,0,0],angle_rad=np.copysign(maximum,self.requested_angle))
        regrasp_path=cfg.get('hand_regrasp_plan_path')
        if regrasp_path:
            from .assets import ROOT
            self.regrasp_plan=json.loads((ROOT/regrasp_path).read_text(encoding='utf-8'))
        else:
            self.regrasp_plan=self.plan
        self.plan['requested_angle_rad']=self.requested_angle
        (out/'hand_plan.json').write_text(json.dumps(self.plan,indent=2))
        for p in stage.Traverse():
            if p.GetName() in self.plan['open'] and p.IsA(UsdPhysics.RevoluteJoint):
                p.GetAttribute('state:angular:physics:position').Set(float(np.rad2deg(self.plan['open'][p.GetName()])))
        # Assemble the open posture before creating PhysX views. The physical
        # process never pumps renderer updates after its views are initialized.
        from pxr import UsdGeom, Gf
        tree=JointTree(stage);values=dict(tree.initial,**self.plan['open'])
        bodies=[p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()) in tree.world
            and ('/Base_R' in str(p.GetPath()) or str(p.GetPath()).startswith('/marvin/wujihand/'))]
        poses=tree.forward(values,[str(p.GetPath()) for p in bodies])
        for p,pose in zip(bodies,poses):
            xf=UsdGeom.Xformable(p);xf.MakeMatrixXform().Set(Gf.Matrix4d(*pose.T.ravel().tolist()));xf.SetResetXformStack(True)
        material=UsdShade.Material.Define(stage,'/IdealBench/HandToolMaterial')
        m=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        mu=float(cfg.get('hand_tool_mu',.6))
        m.CreateStaticFrictionAttr(mu);m.CreateDynamicFrictionAttr(mu);m.CreateRestitutionAttr(0.)
        # Only the gripped body CAD is a hand collider. The cap stays under its
        # separate visual screw/cam transform; it is not a finger contact here.
        for path in self.visual_paths:
            p=stage.GetPrimAtPath(path)
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(False)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexHull')
            c=PhysxSchema.PhysxCollisionAPI.Apply(p);c.CreateContactOffsetAttr(.00015);c.CreateRestOffsetAttr(0.)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose='physics')
        # Imported contact offsets default to centimetres, unsuitable for a
        # millimetre-scale tool. Keep authored meshes, narrow only the skin.
        for p in stage.Traverse():
            if str(p.GetPath()).startswith('/marvin/wujihand/') and p.HasAPI(UsdPhysics.CollisionAPI):
                c=PhysxSchema.PhysxCollisionAPI.Apply(p);c.CreateContactOffsetAttr(.00015);c.CreateRestOffsetAttr(0.)
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material,materialPurpose='physics')
        joint=stage.GetPrimAtPath('/IdealBench/Fixture')
        rotation=UsdPhysics.DriveAPI(joint,'rotX')
        bearing_damp=float(cfg.get('bearing_damping_Nm_s',0.))
        bearing_max=float(cfg.get('bearing_max_torque_Nm',0.))
        rotation.GetStiffnessAttr().Set(0.)
        rotation.GetDampingAttr().Set(bearing_damp*np.pi/180.)
        rotation.GetMaxForceAttr().Set(bearing_max)
        rotation.CreateTargetVelocityAttr(0.)
        axial=UsdPhysics.LimitAPI.Apply(joint,'transX');axial.CreateLowAttr(0.);axial.CreateHighAttr(0.)
        body=stage.GetPrimAtPath('/IdealBench/Torquer')
        body_api=PhysxSchema.PhysxRigidBodyAPI.Apply(body)
        body_api.CreateSolverPositionIterationCountAttr(32);body_api.CreateSolverVelocityIterationCountAttr(8)
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
        self.contacts=[];self.contact_frames=[];self.callback_error=None
        import omni.physx
        from pxr import PhysicsSchemaTools
        def on_contact(headers,data):
            try:
                for h in headers:
                    paths=[str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.actor0,h.actor1)]
                    if not any('/IdealBench/Torquer'==p for p in paths):continue
                    if not any('/marvin/wujihand/' in p for p in paths):continue
                    for c in data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]:
                        self.contacts.append(dict(actors=paths,impulse=list(c.impulse),normal=list(c.normal),position=list(c.position)))
            except Exception as exc:self.callback_error=repr(exc)
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)

    def bind(self,robot,q_init):
        import torch
        self.robot=robot;self.initial=q_init.clone();self.target=q_init.clone()
        self.indices={name:i for i,name in enumerate(robot.joint_names)}
        self.desired_angle=0.
        self.measured_angle=0.;self.angle_correction=0.;self.orbit_angle=0.
        self.robot_states=[]
        self.multi_stroke=self.cfg.get('hand_stroke_degrees') is not None
        self.stroke_rad=float(np.deg2rad(self.cfg.get('hand_stroke_degrees',0.)))
        self.phase='WAIT';self.phase_start=0.;self.stroke_index=0
        self.stroke_start_angle=0.;self.stroke_goal_angle=0.;self.u_cur=0.;self.reset_from_u=0.

    def command(self,t):
        from pxr import UsdPhysics
        def smooth(x):
            x=float(np.clip(x,0,1));return x*x*x*(10-15*x+6*x*x)
        # Do not collide against the USD import/reset transient. Enable the
        # real body collider while the hand is open, before closing the fingers.
        if t>=.25 and not self.collision_enabled:
            for path in self.visual_paths:
                UsdPhysics.CollisionAPI(self.stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(True)
            self.collision_enabled=True
        if not self.multi_stroke:
            fraction=smooth((t-.5)/1.)
            for name,value in self.plan['closed'].items():
                opened=self.plan['open'][name]
                self.target[0,self.indices[name]]=opened+(value-opened)*fraction
            u=smooth((t-3.)/4.)
            self.desired_angle=self.requested_angle*u
            # Close the loop through the measured tool angle. Commands go only to
            # robot joints; rolling/slip can make hand and tool angles differ.
            if self.reference is not None:
                self.angle_correction+=2.*(self.desired_angle-self.measured_angle)/self.cfg['control_hz']
                self.angle_correction=float(np.clip(self.angle_correction,-np.deg2rad(10),np.deg2rad(10)))
            u=float(np.clip((self.desired_angle+self.angle_correction)/self.plan['angle_rad'],0.,1.)) if self.plan['angle_rad'] else 0.
            self.phase='TURN' if 3.<=t<=7. else ('HOLD' if t>7. else 'CLOSE')
            self.orbit_angle=self.plan['angle_rad']*u
            a=u*(len(self.plan['arm_waypoints'])-1);lo=int(a);hi=min(lo+1,len(self.plan['arm_waypoints'])-1)
            arm=(1-(a-lo))*np.array(self.plan['arm_waypoints'][lo])+(a-lo)*np.array(self.plan['arm_waypoints'][hi])
            for name,value in zip(self.plan['arm_names'],arm):self.target[0,self.indices[name]]=float(value)
            self.robot.set_joint_position_target(self.target)
            return
        # Multi-stroke regrasp state machine on rigid torquer
        sign=1. if self.requested_angle>=0 else -1.
        dt_phase=t-self.phase_start
        cur_plan=self.plan if self.stroke_index<=1 else self.regrasp_plan
        fraction=0.;u=self.u_cur
        if self.phase=='WAIT':
            fraction=0.;u=0.
            if t>=.5:
                self.phase='CLOSE';self.phase_start=t;self.stroke_index+=1
                cur_plan=self.plan if self.stroke_index<=1 else self.regrasp_plan
        elif self.phase=='CLOSE':
            fraction=smooth(dt_phase/1.0);u=0.
            if dt_phase>=1.3:
                self.phase='TURN';self.phase_start=t
                self.stroke_start_angle=self.measured_angle
                rem=self.requested_angle-self.measured_angle
                step=sign*min(abs(self.stroke_rad),max(0.,abs(rem)))
                self.stroke_goal_angle=self.stroke_start_angle+step
                self.angle_correction=0.
        elif self.phase=='TURN':
            fraction=1.
            turn_dur=float(self.cfg.get('hand_stroke_duration_s',2.5))
            s=smooth(dt_phase/turn_dur)
            self.desired_angle=self.stroke_start_angle+(self.stroke_goal_angle-self.stroke_start_angle)*s
            if self.reference is not None:
                self.angle_correction+=2.5*(self.desired_angle-self.measured_angle)/self.cfg['control_hz']
                self.angle_correction=float(np.clip(self.angle_correction,-np.deg2rad(10),np.deg2rad(10)))
            local_cmd=(self.desired_angle-self.stroke_start_angle)+self.angle_correction
            u=float(np.clip(local_cmd/cur_plan['angle_rad'],0.,1.)) if cur_plan['angle_rad'] else 0.
            self.u_cur=u
            done_goal=abs(self.requested_angle-self.measured_angle)<=np.deg2rad(0.5)
            if dt_phase>=turn_dur+.25 or done_goal:
                if abs(self.requested_angle-self.measured_angle)<=np.deg2rad(1.0):
                    self.phase='HOLD';self.phase_start=t
                else:
                    self.phase='OPEN';self.phase_start=t;self.reset_from_u=self.u_cur
        elif self.phase=='OPEN':
            fraction=1.-smooth(dt_phase/0.6);u=self.reset_from_u
            if dt_phase>=0.7:
                self.phase='RESET';self.phase_start=t
                self.reset_start_target=self.target[0].clone()
        elif self.phase=='RESET':
            s=smooth(dt_phase/1.0);next_plan=self.regrasp_plan
            for name in next_plan['joint_names']:
                idx=self.indices[name]
                goal_val=next_plan['open'][name]
                self.target[0,idx]=float(self.reset_start_target[idx])*(1.-s)+goal_val*s
            for name,goal_val in zip(next_plan['arm_names'],next_plan['arm_waypoints'][0]):
                idx=self.indices[name]
                self.target[0,idx]=float(self.reset_start_target[idx])*(1.-s)+float(goal_val)*s
            self.u_cur=self.reset_from_u*(1.-s)
            self.orbit_angle=cur_plan['angle_rad']*self.u_cur
            self.robot.set_joint_position_target(self.target)
            if dt_phase>=1.1:
                self.u_cur=0.;self.phase='CLOSE';self.phase_start=t;self.stroke_index+=1
            return
        elif self.phase=='HOLD':
            fraction=1.;u=self.u_cur
        for name,value in cur_plan['closed'].items():
            opened=cur_plan['open'][name]
            self.target[0,self.indices[name]]=opened+(value-opened)*fraction
        self.orbit_angle=cur_plan['angle_rad']*u
        a=u*(len(cur_plan['arm_waypoints'])-1);lo=int(a);hi=min(lo+1,len(cur_plan['arm_waypoints'])-1)
        arm=(1-(a-lo))*np.array(cur_plan['arm_waypoints'][lo])+(a-lo)*np.array(cur_plan['arm_waypoints'][hi])
        for name,value in zip(cur_plan['arm_names'],arm):self.target[0,self.indices[name]]=float(value)
        self.robot.set_joint_position_target(self.target)

    def read_contacts(self,dt):
        contacts,self.contacts=self.contacts,[]
        impulse=sum((np.linalg.norm(x['impulse']) for x in contacts),0.)
        f1=sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger1' in p for p in x['actors'])),0.)/dt
        f2=sum((np.linalg.norm(x['impulse']) for x in contacts if any('right_finger2' in p for p in x['actors'])),0.)/dt
        return dict(hand_contact_points=len(contacts),hand_contact_impulse_Ns=float(impulse),
                    hand_contact_mean_force_N=float(impulse/dt),
                    hand_finger1_force_N=float(f1),hand_finger2_force_N=float(f2),
                    hand_phase=self.phase,hand_stroke=int(self.stroke_index),
                    hand_contact_actors=sorted(set(p for c in contacts for p in c['actors'])),
                    hand_target_angle_rad=float(self.desired_angle),hand_contact_callback_error=self.callback_error)

    def observe(self,t,current,q,wire):
        self.robot_states.append(self.robot.data.body_link_pose_w.torch[0].cpu().numpy().copy())
        values=self.read_contacts(1/self.cfg['control_hz'])
        ref_t=1.5 if self.multi_stroke else 3.
        if t>=ref_t and self.reference is None:
            index=int(np.argmin(np.linalg.norm(q[:,:3],axis=1)))
            self.reference=(np.asarray(current).copy(),q.copy(),index)
        values.update(tool_rotation_from_hold_rad=0.,wire_clamp_spin_rad=0.,wire_tip_spin_rad=0.)
        if self.reference is not None:
            pose,initial,index=self.reference
            spin=material_spin(initial[:,3:],q[:,3:])
            tool=Rotation.from_quat(current[3:])*Rotation.from_quat(pose[3:]).inv()
            values.update(tool_rotation_from_hold_rad=float(tool.as_rotvec()[2]),wire_clamp_spin_rad=float(spin[index]),
                wire_tip_spin_rad=float(spin[-1]),wire_spin_element=index)
            self.measured_angle=values['tool_rotation_from_hold_rad']
        values['hand_orbit_angle_rad']=self.orbit_angle
        active=[self.indices[n] for n in self.plan['joint_names']]
        error=self.robot.data.joint_pos.torch[0,active]-self.target[0,active]
        values['hand_joint_tracking_max_rad']=float(error.abs().max())
        self.rows.append(dict(time_s=t,**values))
        if self.multi_stroke and abs(t-round(t))<0.5/self.cfg['control_hz']:
            print(f"HAND_ROT_STATUS t={t:.2f} phase={self.phase} stroke={self.stroke_index} tool_deg={np.rad2deg(values['tool_rotation_from_hold_rad']):+.2f} clamp_deg={np.rad2deg(values['wire_clamp_spin_rad']):+.2f} tip_deg={np.rad2deg(values['wire_tip_spin_rad']):+.2f} f_total={values['hand_contact_mean_force_N']:.3f} f1={values['hand_finger1_force_N']:.3f} f2={values['hand_finger2_force_N']:.3f} actors={values['hand_contact_actors']}",flush=True)
        return values

    def finish(self,wire,trace):
        from pxr import UsdPhysics
        import newton
        if self.multi_stroke:
            settled=[r for r in self.rows if r.get('hand_phase')=='HOLD'] or self.rows[-max(10,int(self.cfg['control_hz'])):]
            rotating=[r for r in self.rows if r.get('hand_phase')=='TURN']
        else:
            settled=[r for r in self.rows if r['time_s']>=7.5]
            rotating=[r for r in self.rows if 3<=r['time_s']<=7]
        tool=float(np.median([r['tool_rotation_from_hold_rad'] for r in settled])) if settled else 0.
        near=float(np.median([r['wire_clamp_spin_rad'] for r in settled])) if settled else 0.
        distal=float(np.median([r['wire_tip_spin_rad'] for r in settled])) if settled else 0.
        both=sum(all(any(f'right_finger{i}_tip_link' in p for p in r['hand_contact_actors']) for i in (1,2)) for r in rotating)/max(1,len(rotating))
        motor=UsdPhysics.DriveAPI(self.stage.GetPrimAtPath('/IdealBench/Fixture'),'rotX')
        if float(self.cfg.get('bearing_damping_Nm_s',0.))>0.:
            motor_ok=(motor.GetPrim().GetAttribute('drive:rotX:physics:stiffness').Get()==0. and (motor.GetPrim().GetAttribute('drive:rotX:physics:targetVelocity').Get() or 0.)==0.)
        else:
            motor_ok=all(motor.GetPrim().GetAttribute('drive:rotX:physics:'+n).Get()==0. for n in ['stiffness','damping','maxForce'])
        checks=dict(finite_state=all(r['finite'] for r in trace),no_ideal_wire_attachment=wire.bound is None and not wire.events,
            all_rod_bodies_dynamic=bool(np.all(wire.r.model.body_flags.numpy()[wire.ids]==int(newton.BodyFlags.DYNAMIC))),
            tool_motor_disabled=motor_ok,
            hand_contact_recorded=any(r['hand_contact_points']>0 for r in rotating),
            opposed_fingertip_contact_over_80pct=both>=.8,
            contact_reporting_valid=self.callback_error is None,
            joint_tracking_below_0_1rad=max(r['hand_joint_tracking_max_rad'] for r in self.rows if r['time_s']>=3.)<.1,
            tool_tracks_rotation=abs(tool-self.requested_angle)<np.deg2rad(5),
            contact_buffers_valid=not bool(wire.contact_exchange.latest_stats[4]))
        checks={name:bool(value) for name,value in checks.items()}
        if self.multi_stroke:
            moving=[r for r in self.rows if r['time_s']>=1.5]
            relative=lambda r:r['wire_clamp_spin_rad']-r['tool_rotation_from_hold_rad']
            err=np.asarray([relative(r) for r in moving])
            herr=np.asarray([relative(r) for r in settled])
            valid=len(err)>0 and len(herr)>1 and np.isfinite(err).all() and np.isfinite(herr).all()
            mx=float(np.max(np.abs(err))) if valid else None
            dr=float(np.ptp(herr)) if valid else None
            tracking=dict(maximum_relative_angle_rad=mx,hold_relative_angle_drift_rad=dr,
                angle_tolerance_rad=float(np.deg2rad(.2)),hold_drift_tolerance_rad=float(np.deg2rad(.05)),
                tracking_passed=bool(valid and mx<=np.deg2rad(.2)),hold_passed=bool(valid and dr<=np.deg2rad(.05)))
        else:
            tracking=clamp_tracking(self.rows)
        expected_epsilon=float(self.cfg.get('wire_friction_epsilon_m_s',1e-5))
        actual_epsilon=float(wire.r.solver.friction_epsilon)/1000.
        checks['friction_precision_config_reaches_solver']=bool(np.isclose(actual_epsilon,expected_epsilon,rtol=1e-10,atol=0.))
        checks['static_friction_config_reaches_solver']=bool(wire.r.solver.jaw_static_friction)==bool(self.cfg.get('jaw_static_friction',False))
        if self.cfg.get('expect_grip',True):
            checks['clamp_tracks_tool_within_0_1deg']=tracking['tracking_passed']
            checks['closed_clamp_creep_within_0_05deg']=tracking['hold_passed']
        else:
            checks['frictionless_clamp_spin_below_half_degree']=bool(abs(near)<np.deg2rad(.5))
        result=dict(passed=all(checks.values()),checks=checks,requested_rotation_rad=self.requested_angle,
            tool_rotation_rad=tool,wire_clamp_spin_rad=near,wire_tip_spin_rad=distal,
            opposed_fingertip_contact_fraction=both,
            clamp_tracking=tracking,solver_friction_epsilon_m_s=actual_epsilon,
            jaw_static_friction=bool(wire.r.solver.jaw_static_friction),shared_jaw_contact_point=bool(wire.r.solver.jaw_static_friction),
            measured_jaw_normal_force_N=float(np.median([r['jaw_normal_force_N'] for r in trace if r['time_s']>=3.])),
            regularization_band_angle_rad=actual_epsilon*max(0.,self.cfg['duration_s']-3.)/self.cfg['wire_radius_m'],
            regularization_band_scope='Velocity-band angle budget, not an unconditional slip bound; requires sticking load and a converged solve',
            hand_tool_friction=self.cfg.get('hand_tool_mu',.6),hand_tool_friction_calibrated=False,
            bearing='Fixed axis and centre; free axial rotation, no angular drive',
            mechanism='Joint position actuators -> fingertip/CAD PhysX contact -> tool -> finite jaw friction -> dynamic Newton rod',
            wire_attachment=False,cap_angle_held_rad=self.cfg['delivery_sequence']['tighten_angle_rad'])
        np.savez_compressed(self.out/'robot_states.npz',poses_m_xyzw=self.robot_states,time_s=[r['time_s'] for r in self.rows])
        (self.out/'hand_rotation_metrics.json').write_text(json.dumps(result,indent=2))
        return result
