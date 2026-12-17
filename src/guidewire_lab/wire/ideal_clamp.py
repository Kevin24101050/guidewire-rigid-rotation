"""GPU-batched ideal clamp on the original full-length Newton rod.

The minimum loop has one external constraint and no surface contacts. Its
reaction follows whole-rod linear/angular momentum balance, including the
prescribed element's mass and known external forces. A rigid-mode *initial
guess* accelerates the native local solve without changing its inertial
targets, material energy, constraints, or final dynamic degrees of freedom.
"""
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation
from .runtime import WireRuntime
from .material import segment_lengths,rest_points
wp.set_module_options({'fuse_fp':False})

@wp.kernel
def warm_candidate(ids:wp.array(dtype=int),anchor:wp.array(dtype=int),history:wp.array(dtype=wp.transform),old_velocity:wp.array(dtype=wp.spatial_vector),
                   dt:float,q:wp.array(dtype=wp.transform)):
    i=ids[wp.tid()];b=anchor[0]
    if b>=0 and i!=b:
        old=history[b];v=old_velocity[0];omega=wp.spatial_bottom(v);angle=wp.length(omega)*dt
        incremental=wp.quat_identity()
        if angle>0.:incremental=wp.quat_from_axis_angle(wp.normalize(omega),angle)
        prediction=wp.transform(wp.transform_get_translation(old)+wp.spatial_top(v)*dt,incremental*wp.transform_get_rotation(old))
        correction=q[b]*wp.transform_inverse(prediction)
        candidate=correction*q[i]
        q[i]=wp.transform(wp.transform_get_translation(candidate),wp.normalize(wp.transform_get_rotation(candidate)))

class IdealVBD(newton.solvers.SolverVBD):
    def _initialize_rigid_bodies(self,state_in,control,contacts,dt,refresh):
        super()._initialize_rigid_bodies(state_in,control,contacts,dt,refresh)
        if hasattr(self,'ideal_anchor'):
            wp.launch(warm_candidate,dim=self.ideal_ids.size,
                inputs=[self.ideal_ids,self.ideal_anchor,self.ideal_history,self.ideal_old_velocity,dt,state_in.body_q],device=self.device)

@wp.kernel
def momentum(ids:wp.array(dtype=int),q:wp.array(dtype=wp.transform),v:wp.array(dtype=wp.spatial_vector),
             f:wp.array(dtype=wp.spatial_vector),mass:wp.array(dtype=float),inertia:wp.array(dtype=wp.mat33),
             gravity:wp.vec3,balance:wp.array(dtype=wp.float64)):
    i=ids[wp.tid()];pose=q[i];rot=wp.transform_get_rotation(pose);R=wp.quat_to_matrix(rot)
    x=wp.vec3d(wp.transform_get_translation(pose));linear=wp.vec3d(wp.spatial_top(v[i]));m=wp.float64(mass[i])
    P=m*linear;spin=wp.vec3d((R*inertia[i]*wp.transpose(R))*wp.spatial_bottom(v[i]));H=wp.cross(x,P)+spin
    external=wp.vec3d(wp.spatial_top(f[i]))+m*wp.vec3d(gravity)
    moment=wp.cross(x,external)+wp.vec3d(wp.spatial_bottom(f[i]))
    for k in range(3):
        wp.atomic_add(balance,k,P[k]);wp.atomic_add(balance,k+3,H[k])
        wp.atomic_add(balance,k+6,external[k]);wp.atomic_add(balance,k+9,moment[k])

@wp.kernel
def prescribe(anchor:wp.array(dtype=int),mode:wp.array(dtype=int),relative:wp.array(dtype=wp.transform),driver:wp.array(dtype=wp.transform),
              fraction:float,frame_dt:float,substep_dt:float,q:wp.array(dtype=wp.transform),v:wp.array(dtype=wp.spatial_vector),
              old_v:wp.array(dtype=wp.spatial_vector),current_driver:wp.array(dtype=wp.transform)):
    b=anchor[0]
    p0=wp.transform_get_translation(driver[0]);p1=wp.transform_get_translation(driver[1])
    r0=wp.transform_get_rotation(driver[0]);r1=wp.transform_get_rotation(driver[1])
    rot=wp.quat_slerp(r0,r1,fraction);pose=wp.transform(p0+(p1-p0)*fraction,rot);current_driver[0]=pose
    if b>=0:
        if mode[0]==0:
            old_v[0]=v[b]
            delta=r1*wp.quat_inverse(r0)
            if delta[3]<0.:delta=-delta
            axis,angle=wp.quat_to_axis_angle(delta);omega=axis*(angle/frame_dt)
            lever=wp.quat_rotate(rot,wp.transform_get_translation(relative[0]))
            linear=(p1-p0)/frame_dt+wp.cross(omega,lever)
            target=pose*relative[0]
            q[b]=wp.transform(wp.transform_get_translation(target),wp.normalize(wp.transform_get_rotation(target)))
            v[b]=wp.spatial_vector(linear,omega)
        else:
            old_pose=q[b];old_pos=wp.transform_get_translation(old_pose);old_rot=wp.transform_get_rotation(old_pose)
            origin=wp.transform_get_translation(pose);axis=wp.quat_rotate(rot,wp.vec3(0.,0.,1.))
            offset=old_pos-origin;axial=wp.dot(offset,axis);new_pos=origin+axis*axial
            velocity=v[b];old_linear=wp.spatial_top(velocity);old_angular=wp.spatial_bottom(velocity)
            projected_linear=axis*wp.dot(old_linear,axis)+(new_pos-old_pos)/substep_dt
            q[b]=wp.transform(new_pos,old_rot);v[b]=wp.spatial_vector(projected_linear,old_angular)

@wp.kernel
def restore_anchor_velocity(anchor:wp.array(dtype=int),mode:wp.array(dtype=int),driver:wp.array(dtype=wp.transform),relative:wp.array(dtype=wp.transform),
                            current:wp.array(dtype=wp.transform),frame_dt:float,v0:wp.array(dtype=wp.spatial_vector),v1:wp.array(dtype=wp.spatial_vector)):
    b=anchor[0]
    if b>=0 and mode[0]==0:
        r0=wp.transform_get_rotation(driver[0]);r1=wp.transform_get_rotation(driver[1]);delta=r1*wp.quat_inverse(r0)
        if delta[3]<0.:delta=-delta
        axis,angle=wp.quat_to_axis_angle(delta);omega=axis*(angle/frame_dt)
        lever=wp.quat_rotate(wp.transform_get_rotation(current[0]),wp.transform_get_translation(relative[0]))
        linear=(wp.transform_get_translation(driver[1])-wp.transform_get_translation(driver[0]))/frame_dt+wp.cross(omega,lever)
        velocity=wp.spatial_vector(linear,omega);v0[b]=velocity;v1[b]=velocity

@wp.kernel
def compliant_jaw_force(body_id:wp.array(dtype=int),grip:wp.array(dtype=float),pose:wp.array(dtype=wp.transform),
                        relative:wp.array(dtype=wp.transform),driver_speed:wp.array(dtype=float),
                        q:wp.array(dtype=wp.transform),qd:wp.array(dtype=wp.spatial_vector),
                        body_f:wp.array(dtype=wp.spatial_vector),wrench:wp.array(dtype=wp.float64)):
    b=body_id[0]
    if b>=0:
        tool=pose[0];rot=wp.transform_get_rotation(tool);axis=wp.quat_rotate(rot,wp.vec3(0.,0.,1.))
        origin=wp.transform_get_translation(tool);target=tool*relative[0]
        point=wp.transform_get_translation(q[b]);target_point=wp.transform_get_translation(target)
        error=target_point-point
        axial_error_m=wp.dot(error,axis)/1000.
        radial_error=(error-axis*wp.dot(error,axis))/1000.
        velocity=wp.spatial_top(qd[b])/1000.;axial_speed_m_s=wp.dot(velocity,axis)
        radial_velocity=velocity-axis*axial_speed_m_s
        axial_force_N=wp.clamp(grip[1]*axial_error_m+grip[2]*(driver_speed[0]-axial_speed_m_s),-grip[0],grip[0])
        radial_force=radial_error*grip[4]-radial_velocity*grip[5]
        radial_len=wp.length(radial_force)
        if radial_len>grip[3] and radial_len>1.e-9:radial_force=radial_force*(grip[3]/radial_len)
        force_N=radial_force+axis*axial_force_N
        body_f[b]=wp.spatial_vector(force_N*1000.,wp.vec3(0.))
        reaction=-force_N;center=origin+wp.quat_rotate(rot,wp.transform_get_translation(relative[0]))
        moment=wp.cross((point-center)/1000.,reaction)
        for k in range(3):
            wrench[k]=wp.float64(reaction[k]);wrench[k+3]=wp.float64(moment[k])

class IdealClampWire:
    """One host exchange per control frame; all rod substeps stay on the GPU."""
    def __init__(self,cfg,tool_com_m=(0.,0.,0.),*,world_from_n=None,origin_m=None,setup=None,
                 initial_points_world_m=None,material_rest_rotation_xyzw=None):
        self.cfg=cfg;self.frame_dt=1/cfg['control_hz'];self.dt=1/cfg['wire_hz'];self.substeps=round(self.frame_dt/self.dt)
        if self.substeps<2 or self.substeps%2 or abs(self.substeps*self.dt-self.frame_dt)>1e-10:
            raise ValueError('wire_hz/control_hz must be an even integer')
        h=segment_lengths();points=rest_points(h);rot=Rotation.from_matrix([[0,1,0],[0,0,1],[1,0,0]])
        points=rot.apply(points-.5*(points[182]+points[183]))
        frame=world_from_n if world_from_n is not None else Rotation.identity();origin=np.asarray(origin_m if origin_m is not None else [0.,0.,0.])
        self.gravity_n=frame.inv().apply(cfg.get('gravity',[0,0,0]));self.contacts_enabled=setup is not None;self.contact_exchange=None
        r_cfg=dict(exchange_hz=cfg['wire_hz'],gravity=cfg.get('gravity',[0,0,0]),newton_origin_m=origin.tolist(),newton_frame_quat_xyzw=frame.as_quat().tolist(),contact_stiffness_N_m=cfg.get('contact_stiffness_N_m',400.),
            solver_iterations=cfg['solver_iterations'],pin_wire_root=False,use_material_rest_shape=True,
            balanced_wire_initialization=True,rigid_contact_hard=cfg.get('rigid_contact_hard',False),ideal_clamp_preconditioner=cfg.get('ideal_clamp_preconditioner',not bool(cfg.get('torquer_physical_jaws'))),wire_solver_mode=cfg.get('wire_solver_mode','legacy'))
        r_cfg['wire_backend']=cfg.get('wire_backend','native')
        r_cfg['chain_linear_backend']=cfg.get('chain_linear_backend','tiled')
        for key in ('chain_adaptive_force_tolerance_N','chain_adaptive_torque_tolerance_Nm','chain_max_step_translation_mm','chain_max_step_angle_rad','wire_friction_epsilon_m_s','jaw_static_friction'):
            if key in cfg:r_cfg[key]=cfg[key]
        r_cfg['collision_broad_phase']=cfg.get('collision_broad_phase')
        r_cfg['rigid_contact_max']=cfg.get('rigid_contact_max',8192)
        placed=frame.apply(points)+origin
        if initial_points_world_m is not None:
            placed=np.asarray(initial_points_world_m,float)
            if placed.shape!=(len(h)+1,3) or not np.isfinite(placed).all():
                raise ValueError('Initial guidewire placement requires finite N+1 world endpoints')
            if np.max(abs(np.linalg.norm(np.diff(placed,axis=0),axis=1)-h))>1e-8:
                raise ValueError('Initial guidewire placement must preserve material segment lengths')
            # A bent loading route carries elastic energy. It must never be
            # balanced as if it were a rigid placement of the natural shape.
            r_cfg['balanced_wire_initialization']=False
            r_cfg['material_rest_rotation_xyzw']=material_rest_rotation_xyzw
            from .initialization import configure_precision
            configure_precision()
        self.r=WireRuntime([],r_cfg,initial_points=placed)
        self.r.cfg['contact_conditioning']=cfg.get('contact_conditioning')
        self.r.cfg['body_contact_slots']=cfg.get('body_contact_slots',8192)
        if setup:self.contact_exchange=setup(self.r)
        self.r.finalize();r=self.r;m=r.model;s=r.solver;self.ids=np.array(r.wire['bodies']);m.gravity.zero_()
        if self.contact_exchange:self.contact_exchange.finalize(self.ids)
        self.anchor=wp.array([-1],dtype=int,device=m.device);self.anchor_mode=wp.array([0],dtype=int,device=m.device);self.relative=wp.array([wp.transform_identity()],dtype=wp.transform,device=m.device)
        self.driver=wp.array([wp.transform_identity(),wp.transform_identity()],dtype=wp.transform,device=m.device)
        self.current=wp.array([wp.transform_identity()],dtype=wp.transform,device=m.device)
        self.old_v=wp.zeros(1,dtype=wp.spatial_vector,device=m.device);self.impulse=wp.zeros(1,dtype=wp.spatial_vector,device=m.device)
        self.history=wp.clone(s.body_q_prev);self.tool_com=wp.vec3(*(np.asarray(tool_com_m)*1000.))
        self.body_ids=wp.array(self.ids,dtype=int,device=m.device)
        self.balance0=wp.zeros(12,dtype=wp.float64,device=m.device);self.balance1=wp.zeros(12,dtype=wp.float64,device=m.device)
        s.ideal_ids=self.body_ids;s.ideal_anchor=self.anchor;s.ideal_history=self.history;s.ideal_old_velocity=self.old_v
        self.bound=None;self.relative_cpu=None;self.events=[]
        self.guide_active=False;self.guide_body_id=-1;self.guide_axis_error_m=0.
        self.compliant_mode=bool(cfg.get('compliant_threaded_clamp',False));self.compliant_body_id=-1;self.compliant_grip_body_id=-1
        self.compliant_grip=wp.zeros(6,dtype=float,device=m.device);self.compliant_wrench=wp.zeros(6,dtype=wp.float64,device=m.device)
        self.compliant_body=wp.array([-1],dtype=int,device=m.device)
        self.compliant_relative=wp.array([wp.transform_identity()],dtype=wp.transform,device=m.device)
        self.compliant_relative_cpu=None
        self.driver_speed=wp.zeros(1,dtype=float,device=m.device)
        self.balance_diagnostic=None;self.free_balance_samples=0
        self.free_balance_peak_force_N=0.;self.free_balance_peak_torque_Nm=0.
        if cfg.get('initial_loaded_wire_state'):
            from ..assets import ROOT
            path=(ROOT/cfg['initial_loaded_wire_state']).resolve()
            if not path.is_relative_to(ROOT):raise ValueError('Initial loaded state must be inside the experiment')
            loaded=np.load(path)['rod_q_mm_xyzw'].astype(np.float64)
            if loaded.shape!=(len(self.ids),7) or not np.isfinite(loaded).all() or not np.allclose(np.linalg.norm(loaded[:,3:],axis=1),1.,atol=1e-5):
                raise ValueError('Invalid already-loaded initial rod state')
            # Initial condition only: constitutive rest shape and all body flags
            # remain original. No pose prescriptions are added to any time step.
            q=r.a.body_q.numpy();q[self.ids]=loaded
            for state in [r.a,r.b]:state.body_q.assign(q);state.body_qd.zero_()
            r.wire['initial_poses']=loaded
        if hasattr(s,'configure_chain'):
            precise=r.wire.get('initial_poses',r.a.body_q.numpy()[self.ids].astype(np.float64))
            s.configure_chain(self.ids,precise)
            precise_initial=wp.clone(s.q64)
        initial_q=wp.clone(r.a.body_q);initial_v=wp.clone(r.a.body_qd)
        self._substep(0.)
        wp.synchronize_device(m.device)
        with wp.ScopedCapture(device=m.device) as capture:
            for k in range(self.substeps):self._substep((k+1)/self.substeps)
        self.graph=capture.graph
        wp.capture_launch(self.graph);wp.synchronize_device(m.device)
        # Kernel compilation/capture must not relax a preloaded loading route
        # or leave contact/constitutive history from unreported physics steps.
        s.reset(r.a,flags=0)
        for state in (r.a,r.b):
            wp.copy(state.body_q,initial_q);wp.copy(state.body_qd,initial_v)
        wp.copy(s.body_q_prev,initial_q);wp.copy(self.history,initial_q)
        if hasattr(s,'configure_chain'):
            wp.copy(s.q64,precise_initial);s.reset_precise_state();s.begin_reaction_frame()
        self.old_v.zero_()
        m.gravity.assign(np.asarray([self.gravity_n*1000.],np.float32))

    def _substep(self,fraction):
        r=self.r;wp.copy(self.history,r.solver.body_q_prev)
        wp.launch(prescribe,dim=1,inputs=[self.anchor,self.anchor_mode,self.relative,self.driver,fraction,self.frame_dt,self.dt,r.a.body_q,r.a.body_qd,self.old_v,self.current],device=r.model.device)
        if self.contact_exchange:self.contact_exchange.prescribe(fraction,self.frame_dt)
        if self.contacts_enabled:r.pipeline.collide(r.a,r.contacts,dt=self.dt)
        r.solver.step(r.a,r.b,r.control,r.contacts if self.contacts_enabled else None,self.dt)
        if self.contact_exchange:self.contact_exchange.accumulate(r.b.body_q,self.history,self.dt)
        wp.launch(restore_anchor_velocity,dim=1,inputs=[self.anchor,self.anchor_mode,self.driver,self.relative,self.current,self.frame_dt,r.a.body_qd,r.b.body_qd],device=r.model.device)
        r.a,r.b=r.b,r.a

    def latch(self,tool_pose_m,time_s=0.,maximum_capture_distance_m=.0005):
        if self.bound is not None:return self.bound
        self.guide_active=False;self.guide_body_id=-1;self.anchor_mode.assign(np.array([0],np.int32))
        q=self.r.a.body_q.numpy();pose=np.asarray(tool_pose_m,float);rot=Rotation.from_quat(pose[3:])
        centers=q[self.ids,:3]/1000.;tangent=Rotation.from_quat(q[self.ids,3:]).apply(np.tile([0.,0.,1.],(len(self.ids),1)))
        d=pose[:3]-centers;u=np.clip(np.sum(d*tangent,axis=1),-.5*self.r.h,.5*self.r.h)
        distance=np.linalg.norm(centers+u[:,None]*tangent-pose[:3],axis=1);index=int(np.argmin(distance))
        if distance[index]>maximum_capture_distance_m:raise ValueError('Guidewire is outside the ideal clamp capture region')
        b=int(self.ids[index]);relative_p=rot.inv().apply(q[b,:3]-pose[:3]*1000.);relative_r=rot.inv()*Rotation.from_quat(q[b,3:])
        self.relative_cpu=np.r_[relative_p,relative_r.as_quat()]
        self.relative.assign(self.relative_cpu.astype(np.float32)[None,:]);self.anchor.assign(np.array([b],np.int32))
        flags=self.r.model.body_flags.numpy();flags[b]=int(newton.BodyFlags.KINEMATIC);self.r.model.body_flags.assign(flags)
        self.r.solver._refresh_kinematic_state();self.bound=b;self.anchor_mode.assign(np.array([0],np.int32))
        self.events.append(dict(event='latch',time_s=time_s,rod_element=index,capture_distance_m=float(distance[index]),constraint='six_dof_ideal',source_mass_unchanged=True))
        return b

    def release(self,time_s=0.):
        if self.bound is None:return
        b=self.bound;q=self.r.a.body_q.numpy()[b].copy();v=self.r.a.body_qd.numpy()[b].copy()
        flags=self.r.model.body_flags.numpy();flags[b]=int(newton.BodyFlags.DYNAMIC);self.r.model.body_flags.assign(flags)
        self.r.solver._refresh_kinematic_state();self.anchor.assign(np.array([-1],np.int32));self.bound=None
        self.guide_active=True
        self.events.append(dict(event='release',time_s=time_s,rod_element=int(np.flatnonzero(self.ids==b)[0]),
                                pose_unchanged=bool(np.array_equal(q,self.r.a.body_q.numpy()[b])),velocity_unchanged=bool(np.array_equal(v,self.r.a.body_qd.numpy()[b]))))

    def advance(self,previous_pose_m,current_pose_m,*,body_poses_world=None,body_com_world=None,
                grip_limit_N=0.,driver_axis_speed_m_s=0.):
        poses=np.asarray([previous_pose_m,current_pose_m],np.float32);poses[:,:3]*=1000.
        self.driver.assign(poses);self.balance0.zero_();self.balance1.zero_()
        r=self.r;g=wp.vec3(*(self.gravity_n*1000.))
        if self.compliant_mode:
            self.guide_active=False;self.guide_body_id=-1;self.anchor.assign(np.array([-1],np.int32));self.anchor_mode.assign(np.array([0],np.int32))
            qstate=r.a.body_q.numpy();pose=np.asarray(current_pose_m,float);rot=Rotation.from_quat(pose[3:])
            centers=qstate[self.ids,:3].astype(float)/1000.
            tangent=Rotation.from_quat(qstate[self.ids,3:].astype(float)).apply(np.tile([0.,0.,1.],(len(self.ids),1)))
            delta=pose[:3]-centers;u=np.sum(delta*tangent,axis=1);projected=centers+u[:,None]*tangent
            index=int(np.argmin(np.linalg.norm(projected-pose[:3],axis=1)));nearest=int(self.ids[index])
            if grip_limit_N>0.:
                if self.compliant_grip_body_id<0:
                    self.compliant_grip_body_id=nearest
                    gp=qstate[nearest,:3].astype(float)/1000.;grot=Rotation.from_quat(qstate[nearest,3:].astype(float))
                    self.compliant_relative_cpu=np.r_[rot.inv().apply(gp-pose[:3])*1000.,(rot.inv()*grot).as_quat()]
                    self.compliant_relative.assign(np.asarray([self.compliant_relative_cpu],np.float32))
                body=self.compliant_grip_body_id
            else:
                self.compliant_grip_body_id=-1;body=nearest
            self.compliant_body_id=body
            normal_force_N=max(0.,grip_limit_N)/max(float(self.cfg.get('wire_mu',0.05)),1.e-9)
            radial_limit=max(0.002,min(0.05,normal_force_N)) if grip_limit_N<=0. else normal_force_N
            self.compliant_grip.assign(np.array([max(0.,grip_limit_N),200.,0.05,radial_limit,100.,0.1],np.float32))
            self.driver_speed.assign(np.array([driver_axis_speed_m_s],np.float32))
            self.compliant_body.assign(np.array([body],np.int32));self.compliant_wrench.zero_()
            for state in (r.a,r.b):
                state.body_f.zero_()
                wp.launch(compliant_jaw_force,dim=1,inputs=[self.compliant_body,self.compliant_grip,self.current,self.compliant_relative,self.driver_speed,
                    state.body_q,state.body_qd,state.body_f,self.compliant_wrench],device=r.model.device)
        elif self.guide_active and self.bound is None:
            qsel=r.a.body_q.numpy();pose=np.asarray(current_pose_m,float);rot=Rotation.from_quat(pose[3:])
            centers=qsel[self.ids,:3]/1000.;tangent=Rotation.from_quat(qsel[self.ids,3:]).apply(np.tile([0.,0.,1.],(len(self.ids),1)))
            delta=pose[:3]-centers;u=np.clip(np.sum(delta*tangent,axis=1),-.5*r.h,.5*r.h)
            distance=np.linalg.norm(centers+u[:,None]*tangent-pose[:3],axis=1);index=int(np.argmin(distance));new_body=int(self.ids[index])
            if new_body!=self.guide_body_id:
                flags=r.model.body_flags.numpy()
                if self.guide_body_id>=0:flags[self.guide_body_id]=int(newton.BodyFlags.DYNAMIC)
                flags[new_body]=int(newton.BodyFlags.KINEMATIC);r.model.body_flags.assign(flags);r.solver._refresh_kinematic_state()
                relative_p=rot.inv().apply(qsel[new_body,:3]-pose[:3]*1000.);relative_p[:2]=0.
                self.relative_cpu=np.r_[relative_p,[0.,0.,0.,1.]]
                self.relative.assign(self.relative_cpu.astype(np.float32)[None,:]);self.anchor.assign(np.array([new_body],np.int32))
                self.guide_body_id=new_body
            self.anchor_mode.assign(np.array([1],np.int32))
        elif self.bound is not None:
            self.anchor_mode.assign(np.array([0],np.int32))
        elif self.bound is None:
            if self.guide_body_id>=0:
                flags=r.model.body_flags.numpy();flags[self.guide_body_id]=int(newton.BodyFlags.DYNAMIC);r.model.body_flags.assign(flags);r.solver._refresh_kinematic_state()
            self.guide_body_id=-1;self.anchor.assign(np.array([-1],np.int32));self.anchor_mode.assign(np.array([0],np.int32))
        if hasattr(r.solver,'begin_reaction_frame'):r.solver.begin_reaction_frame()
        if self.contact_exchange:self.contact_exchange.begin_frame(body_poses_world,body_com_world)
        wp.launch(momentum,dim=len(self.ids),inputs=[self.body_ids,r.a.body_q,r.a.body_qd,r.a.body_f,r.model.body_mass,r.model.body_inertia,g,self.balance0],device=r.model.device)
        wp.capture_launch(self.graph)
        self.guide_axis_error_m=0.
        measured_body=self.compliant_body_id if self.compliant_mode else self.guide_body_id
        if measured_body>=0:
            gp=self.r.a.body_q.numpy()[measured_body,:3]/1000.;pose=np.asarray(current_pose_m,float)
            axis=Rotation.from_quat(pose[3:]).apply([0.,0.,1.]);delta=gp-pose[:3]
            self.guide_axis_error_m=float(np.linalg.norm(delta-axis*np.dot(delta,axis)))
        wp.launch(momentum,dim=len(self.ids),inputs=[self.body_ids,r.a.body_q,r.a.body_qd,r.a.body_f,r.model.body_mass,r.model.body_inertia,g,self.balance1],device=r.model.device)
        before=self.balance0.numpy();after=self.balance1.numpy()
        contact_wrench=self.contact_exchange.read_frame(self.frame_dt) if self.contact_exchange else np.zeros(6)
        force=.5*(before[6:9]+after[6:9])+contact_wrench[:3]-(after[:3]-before[:3])/self.frame_dt
        torque_origin=.5*(before[9:12]+after[9:12])+contact_wrench[3:]-(after[3:6]-before[3:6])/self.frame_dt
        self.balance_diagnostic=dict(
            clamped=self.bound is not None,
            whole_rod_force_defect_N=(force/1000.).tolist(),
            whole_rod_moment_defect_about_origin_Nm=(torque_origin/1.e6).tolist(),
            contact_resultant_force_N=(contact_wrench[:3]/1000.).tolist(),
            momentum_rate_force_N=((after[:3]-before[:3])/self.frame_dt/1000.).tolist())
        if self.bound is None and self.compliant_mode:
            wrench=self.compliant_wrench.numpy()
            self.balance_diagnostic['compliant_jaw_reaction_N_Nm']=wrench.tolist()
            return wrench
        if self.bound is None:
            # No clamp exists to supply this wrench. Returning zero is correct
            # for the interface, but must not hide an unconverged rod solve.
            self.free_balance_samples+=1
            self.free_balance_peak_force_N=max(self.free_balance_peak_force_N,float(np.linalg.norm(force)/1000.))
            self.free_balance_peak_torque_Nm=max(self.free_balance_peak_torque_Nm,float(np.linalg.norm(torque_origin)/1.e6))
            return np.zeros(6)
        if hasattr(r.solver,'read_reaction_frame'):
            direct=r.solver.read_reaction_frame(self.substeps)
            self.balance_diagnostic.update(
                constraint_reaction_force_N=(direct[:3]/1000.).tolist(),
                reaction_balance_difference_N=((direct[:3]-force)/1000.).tolist(),
                precise_solver=r.solver.precise_audit())
            force=direct[:3];torque_origin=direct[3:]
        driver=np.asarray(current_pose_m,float);tool_com=driver[:3]*1000.+Rotation.from_quat(driver[3:]).apply(np.asarray(self.tool_com))
        torque=torque_origin-np.cross(tool_com,force)
        return np.r_[force/1000.,torque/1e6]

    def snapshot(self):return self.r.a.body_q.numpy()[self.ids],self.r.a.body_qd.numpy()[self.ids]
