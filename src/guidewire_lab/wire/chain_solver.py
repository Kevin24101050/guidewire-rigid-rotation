"""Whole-rod GPU correction of Newton's native VBD law, with precise internal poses.

The default preserves native material and friction/contact updates. It solves
all neighboring rod blocks together and eliminates prescribed material bodies.
The constraint load is read locally; whole-rod momentum remains an audit.
Opt-in jaw sticking uses bounded tangential contact multipliers with the same
soft normal force; other contacts keep their native friction law.
"""
import numpy as np
import warp as wp
import newton
from newton._src.solvers.vbd.rigid_vbd_kernels import _NUM_CONTACT_THREADS_PER_BODY
from . import chain_gpu_kernels as k
from ._chain_pairs64 import assemble_chain_pairs64
from ._native_contact64 import accumulate_body_body_contacts_per_body_fp64, compute_rigid_contact_forces_fp64
from ._native_duals import update_duals
from .chain_gpu_cr import Reduction
from .static_jaw_friction import clear_sticking_tangents,update_sticking_tangents

_TYPES={wp.float32:(wp.float64,k.cast_float),wp.vec3:(wp.vec3d,k.cast_vec),
        wp.mat33:(wp.mat33d,k.cast_mat),wp.transform:(wp.transformd,k.cast_pose),wp.quat:(wp.quatd,k.cast_quat)}
_PAIR=(
 'm.body_com','m.joint_type','m.joint_enabled','m.joint_parent','m.joint_child',
 'm.joint_X_p','m.joint_X_c','m.joint_axis','s.joint_rod_rest_kb_local','s.joint_rod_rest_twist',
 'm.joint_qd_start','m.joint_target_q_start','s.joint_constraint_start','s.joint_penalty_k','s.joint_rho',
 's.joint_material_k','s.joint_penalty_kd','s.joint_sigma_start','s.joint_C_fric',
 'm.joint_target_ke','m.joint_target_kd','c.joint_target_q','c.joint_target_qd',
 'm.joint_limit_lower','m.joint_limit_upper','m.joint_limit_ke','m.joint_limit_kd',
 's.joint_drive_limit_support','s.joint_drive_lambda','s.joint_limit_lambda',
 's.joint_lambda_lin','s.joint_lambda_ang','s.joint_C0_lin','s.joint_C0_ang',
 's.joint_is_hard','s.rigid_joint_alpha','s.rigid_compliant_alm','m.joint_dof_dim','s.joint_rest_angle')

class ChainSolver(newton.solvers.SolverVBD):
    def __init__(self,model,linear_backend="tiled",adaptive_force_tolerance_N=0.,adaptive_torque_tolerance_Nm=0.,max_step_translation_mm=.1,max_step_angle_rad=.05,jaw_static_friction=False,**kwargs):
        super().__init__(model,**kwargs)
        self.jaw_static_friction=jaw_static_friction
        if jaw_static_friction and (self.rigid_contact_hard or self.rigid_compliant_alm):
            raise ValueError('Static jaw tangents currently require compliant normal penalty contacts')
        mask=[int(jaw_static_friction and 'TorquerJaw' in label) for label in model.shape_label]
        self.static_friction_shapes=wp.array(mask,dtype=int,device=self.device)
        self.static_tangent_history=None
        # Newton finalization adds FREE joints for standalone kinematic robot
        # proxies; only the original leading ROD joints belong to the chain.
        rod_joints=np.flatnonzero(model.joint_type.numpy()==int(newton.JointType.ROD))
        self.n=len(rod_joints)+1
        if not (np.array_equal(rod_joints,np.arange(self.n-1)) and
                np.array_equal(model.joint_parent.numpy()[:self.n-1],np.arange(self.n-1)) and
                np.array_equal(model.joint_child.numpy()[:self.n-1],np.arange(1,self.n)) and
                np.all(model.body_inv_mass.numpy()[self.n:]==0)):
            raise ValueError('ChainSolver requires one ordered rod chain and kinematic external proxies')
        if model.particle_count:raise ValueError('ChainSolver does not integrate particle bodies')
        if np.any(model.body_com.numpy()[:self.n]!=0):
            raise ValueError('ChainSolver currently requires rod frames at their centers of mass')
        self._cast_cache={};self._configured=False
        self.adaptive_force_tolerance=adaptive_force_tolerance_N*1000.
        self.adaptive_torque_tolerance=adaptive_torque_tolerance_Nm*1.e6
        self.max_step_translation=max_step_translation_mm;self.max_step_angle=max_step_angle_rad
        self._iteration_active=wp.ones(1,dtype=int,device=model.device)
        d=model.device;n=model.body_count
        self.q64=wp.empty(n,dtype=wp.transformd,device=d);self.prev64=wp.empty_like(self.q64);self.target64=wp.empty_like(self.q64)
        self.v64=wp.zeros(n,dtype=k.V6,device=d);self.vprev64=wp.zeros_like(self.v64)
        self.before_native=wp.empty_like(model.body_q)
        self.rest64=self._cast('rest',model.body_q,False)
        self.ids=wp.array(np.arange(n,dtype=np.int32),dtype=int,device=d)
        for name,dtype,size in [('dp',k.M6,self.n-1),('dc',k.M6,self.n-1),('cross',k.M6,self.n-1),
            ('fp',k.V6,self.n-1),('fc',k.V6,self.n-1),('force',k.V6,self.n),('diag',k.M6,self.n),
            ('upper',k.M6,self.n),('scale',k.V6,self.n),('B',k.M6,self.n),('U',k.M6,self.n),
            ('rhs',k.V6,self.n),('C',k.M6,self.n),('y',k.V6,self.n),('answer',k.V6,self.n)]:
            setattr(self,name,wp.empty(size,dtype=dtype,device=d))
        self.cf=wp.zeros(n,dtype=wp.vec3d,device=d);self.ct=wp.zeros_like(self.cf)
        self.cl=wp.zeros(n,dtype=wp.mat33d,device=d);self.ca=wp.zeros_like(self.cl);self.cj=wp.zeros_like(self.cl)
        self.fraction=wp.ones(1,dtype=wp.float64,device=d);self.failure=wp.zeros(1,dtype=int,device=d)
        self.reaction_sum=wp.zeros(6,dtype=wp.float64,device=d);self.audit_stats=wp.zeros(4,dtype=wp.float64,device=d)
        self.collect64=None
        if linear_backend == "tiled":
            from .chain_gpu_tiled import Reduction as TiledReduction
            self.reduction=TiledReduction(self.n,d)
        elif linear_backend == "scalar":self.reduction=Reduction(self.n,d)
        else:raise ValueError("Unknown chain linear backend: "+linear_backend)
        self.linear_backend=linear_backend

    def _cast(self,key,a,refresh=True):
        if isinstance(a,float):return wp.float64(a)
        if not isinstance(a,wp.array) or a.dtype not in _TYPES:return a
        dtype,kernel=_TYPES[a.dtype];entry=self._cast_cache.get(key)
        if entry is None or entry[0]!=a.ptr or entry[1].shape!=a.shape:
            out=wp.empty(a.shape,dtype=dtype,device=self.device);self._cast_cache[key]=(a.ptr,out);refresh=True
        else:out=entry[1]
        if refresh:
            pending=getattr(self,'_pending_casts',None)
            if pending is not None:pending.append((a,out))
            else:wp.launch(kernel,dim=a.size,inputs=[a.flatten(),out.flatten()],device=self.device)
        return out

    def _flush_casts(self,label):
        from .chain_casts import prepare,cast_batch
        pending=self._pending_casts;self._pending_casts=None
        if not pending:return
        signature=tuple((a.ptr,b.ptr,a.size) for a,b in pending)
        if not hasattr(self,'_cast_batches'):self._cast_batches={}
        key=(label,signature)
        if key not in self._cast_batches:
            if self.device.is_capturing:raise RuntimeError('Prewarm batched casts before capture')
            self._cast_batches[key]=prepare(pending,self.device)
        pairs,shape=self._cast_batches[key]
        wp.launch(cast_batch,dim=shape,inputs=[pairs],device=self.device)

    def configure_chain(self,ids,precise_pose):
        if not np.array_equal(ids,np.arange(self.n)):raise ValueError('Ordered rod body IDs required')
        q=self.model.body_q.numpy().astype(np.float64);q[ids]=np.asarray(precise_pose,np.float64)
        self.q64.assign(q);self.prev64.assign(q);self.target64.assign(q)
        # Initialization may have balanced the native rest geometry after the
        # Solver constructor; cache the finalized reference, not an earlier copy.
        self.rest64=self._cast('rest',self.model.body_q,True)
        self.v64.zero_();self.vprev64.zero_();self._configured=True

    def reset_precise_state(self):
        self.prev64.assign(self.q64);self.v64.zero_();self.vprev64.zero_()

    def _initialize_rigid_bodies(self,state,control,contacts,dt,refresh):
        if not self._configured:raise RuntimeError('Configure precise rod poses before stepping ChainSolver')
        if self.jaw_static_friction and contacts is not None:
            if self.static_tangent_history is None:
                if self.device.is_capturing:raise RuntimeError('Prewarm static jaw tangent storage before capture')
                self.static_tangent_history=wp.zeros(contacts.rigid_contact_max,dtype=wp.vec3d,device=self.device)
            else:self.static_tangent_history.zero_()
        self._iteration_active.fill_(1)
        wp.launch(k.save_step,dim=self.model.body_count,inputs=[self.q64,self.prev64,self.v64,self.vprev64,state.body_q,self.body_inv_mass_effective],device=self.device)
        super()._initialize_rigid_bodies(state,control,contacts,dt,refresh)
        if self.jaw_static_friction and contacts is not None:
            wp.launch(clear_sticking_tangents,dim=contacts.rigid_contact_max,inputs=[contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,contacts.rigid_contact_shape1,self.static_friction_shapes,
                self.body_body_contact_lambda],device=self.device)
        wp.launch(k.predict,dim=self.model.body_count,inputs=[self.q64,self.prev64,self.target64,self.body_inv_mass_effective,state.body_qd,wp.float64(dt)],device=self.device)
        wp.launch(k.lower_pose,dim=self.model.body_count,inputs=[self.q64,state.body_q],device=self.device)
        self._active_control=control;self._active_contacts=contacts

    def _pair(self,state,control,dt):
        self._pending_casts=[]
        owners={'m':self.model,'s':self,'c':control}
        args=[self.q64,self.prev64,self.rest64]
        for key in _PAIR:
            owner,attr=key.split('.');value=getattr(owners[owner],attr)
            refresh=owner in ('s','c')
            args.append(self._cast('pair:'+key,value,refresh))
        args.append(wp.float64(dt))
        self._flush_casts("pair")
        wp.launch(assemble_chain_pairs64,dim=self.n-1,inputs=args,
            outputs=[self.dp,self.dc,self.cross,self.fp,self.fc],device=self.device)

    def _contact_args(self,contacts,dt):
        self._pending_casts=[]
        s=self;m=self.model;c=contacts
        def sc(name):return self._cast('contact:s.'+name,getattr(s,name))
        def cc(name):return self._cast('contact:c.'+name,getattr(c,name))
        args=[wp.float64(dt),self.ids,self.prev64,self.q64,self._cast('m.com',m.body_com,False),
            sc('body_inv_mass_effective'),wp.float64(self.friction_epsilon),
            *[sc(x) for x in ('body_body_contact_penalty_k','body_body_contact_normal_rho','body_body_contact_material_ke',
            'body_body_contact_material_kd','body_body_contact_material_mu','body_body_contact_tangent_rho','body_body_contact_lambda','body_body_contact_C0')],
            wp.float64(self.rigid_contact_alpha),self.rigid_contact_hard,self.rigid_compliant_alm,
            *[cc(x) for x in ('rigid_contact_count','rigid_contact_shape0','rigid_contact_shape1','rigid_contact_point0','rigid_contact_point1',
            'rigid_contact_offset0','rigid_contact_offset1','rigid_contact_normal','rigid_contact_margin0','rigid_contact_margin1')],m.shape_body,
            self.body_body_contact_buffer_pre_alloc,self.body_body_contact_counts,self.body_body_contact_indices,self.static_friction_shapes]
        self._flush_casts("contact")
        return args

    def _assemble(self,state,control,contacts,dt):
        self._pair(state,control,dt)
        for a in (self.cf,self.ct,self.cl,self.ca,self.cj):a.zero_()
        if contacts is not None:
            wp.launch(accumulate_body_body_contacts_per_body_fp64,dim=self.model.body_count*_NUM_CONTACT_THREADS_PER_BODY,
                inputs=self._contact_args(contacts,dt),outputs=[self.cf,self.ct,self.cl,self.ca,self.cj],device=self.device)
        wp.launch(k.assemble_system,dim=self.n,inputs=[self.n,wp.float64(dt),self.q64,self.target64,self.model.body_mass,self.model.body_inertia,
            self.body_inv_mass_effective,self.cf,self.ct,self.cl,self.ca,self.cj,self.dp,self.dc,self.cross,self.fp,self.fc,
            self.force,self.diag,self.upper,self.scale],device=self.device)

    def _solve_rigid_body_iteration(self,state,state_out,control,contacts,dt):
        # Whole-chain primal solve replaces the local float32 body solves.
        # Native contact/material histories are advanced below on this result.
        # Primal force balance alone does not certify a sticking-contact dual.
        # Run all configured sweeps for this opt-in contact model.
        if not self.jaw_static_friction and self.adaptive_force_tolerance>0.:
            wp.capture_if(self._iteration_active,self._conditional_iteration,state=state,state_out=state_out,control=control,contacts=contacts,dt=dt)
        else:
            self._assemble(state,control,contacts,dt)
            self._apply_iteration(state,state_out,control,contacts,dt)

    def _conditional_iteration(self,state,state_out,control,contacts,dt):
        self._assemble(state,control,contacts,dt)
        self._iteration_active.zero_()
        wp.launch(k.require_iteration,dim=self.n,inputs=[self.force,self.body_inv_mass_effective,wp.float64(self.adaptive_force_tolerance),wp.float64(self.adaptive_torque_tolerance),self._iteration_active],device=self.device)
        wp.capture_if(self._iteration_active,self._apply_iteration,state=state,state_out=state_out,control=control,contacts=contacts,dt=dt)

    def _apply_iteration(self,state,state_out,control,contacts,dt):
        wp.launch(k.scale_system,dim=self.n,inputs=[self.n,self.diag,self.cross,self.scale,self.body_inv_mass_effective,self.force,self.B,self.U,self.rhs],device=self.device)
        self.reduction.solve(self.B,self.U,self.rhs,self.answer,self.failure)
        self.fraction.fill_(1.)
        wp.launch(k.limit_step,dim=self.n,inputs=[self.n,self.answer,self.scale,self.fraction,wp.float64(self.max_step_translation),wp.float64(self.max_step_angle)],device=self.device)
        wp.launch(k.update_pose,dim=self.n,inputs=[self.q64,self.body_inv_mass_effective,self.answer,self.scale,self.fraction],device=self.device)
        wp.launch(k.lower_pose,dim=self.model.body_count,inputs=[self.q64,state.body_q],device=self.device)
        update_duals(self,state,state_out,control,contacts,dt)
        if self.jaw_static_friction and contacts is not None:
            c=contacts
            wp.launch(update_sticking_tangents,dim=c.rigid_contact_max,inputs=[c.rigid_contact_count,
                c.rigid_contact_shape0,c.rigid_contact_shape1,self.static_friction_shapes,self.model.shape_body,self.q64,self.prev64,
                c.rigid_contact_point0,c.rigid_contact_point1,c.rigid_contact_offset0,c.rigid_contact_offset1,c.rigid_contact_normal,
                c.rigid_contact_margin0,c.rigid_contact_margin1,self.body_body_contact_penalty_k,self.body_body_contact_material_mu,
                self.static_tangent_history,self.body_body_contact_lambda],device=self.device)

    def _finalize_rigid_bodies(self,state,state_out,dt):
        self._assemble(state,self._active_control,self._active_contacts,dt)
        # Audit/reaction sampled on the final precise state before native history changes.
        super()._finalize_rigid_bodies(state,state_out,dt)
        wp.launch(k.finish_velocity,dim=self.model.body_count,inputs=[self.q64,self.prev64,self.v64,state_out.body_qd,self.body_inv_mass_effective,wp.float64(dt)],device=self.device)
        wp.copy(state.body_qd,state_out.body_qd)
        self.audit_stats.zero_()
        wp.launch(k.reaction,dim=self.n,inputs=[self.n,self.ideal_anchor,self.q64,self.prev64,self.v64,self.vprev64,self.force,
            self.model.body_mass,self.model.body_inertia,state.body_f,self.model.gravity,wp.float64(dt),self.reaction_sum,self.audit_stats,self.body_inv_mass_effective],device=self.device)

    def begin_reaction_frame(self):
        self.reaction_sum.zero_();self.failure.zero_()

    def read_reaction_frame(self,substeps):
        if int(self.failure.numpy()[0]):raise RuntimeError('Chain factorization produced a nonfinite result')
        return self.reaction_sum.numpy()/substeps

    def precise_audit(self):
        stats=self.audit_stats.numpy()
        return dict(max_local_force_residual_N=float(stats[0]/1000.),sum_local_force_residual_N=(stats[1:]/1000.).tolist())

    def collect_rigid_contact_forces(self,body_q,body_q_prev,contacts,dt):
        if contacts is None:return super().collect_rigid_contact_forces(body_q,body_q_prev,contacts,dt)
        n=contacts.rigid_contact_max
        if self.collect64 is None or self.collect64[0].shape[0]!=n:
            if self.device.is_capturing:raise RuntimeError('Prewarm chain contact output before graph capture')
            d=self.device
            self.collect64=[wp.empty(n,dtype=int,device=d),wp.empty(n,dtype=int,device=d),
                wp.empty(n,dtype=wp.vec3d,device=d),wp.empty(n,dtype=wp.vec3d,device=d),wp.empty(n,dtype=wp.vec3d,device=d)]
            self.collect32=self.collect64[:2]+[wp.empty(n,dtype=wp.vec3,device=d) for _ in range(3)]
        c=contacts;m=self.model
        def cc(name):return self._cast('collect:c.'+name,getattr(c,name))
        def sc(name):return self._cast('collect:s.'+name,getattr(self,name))
        args=[wp.float64(dt),*[cc(x) for x in ('rigid_contact_count','rigid_contact_shape0','rigid_contact_shape1','rigid_contact_point0','rigid_contact_point1',
            'rigid_contact_offset0','rigid_contact_offset1','rigid_contact_normal','rigid_contact_margin0','rigid_contact_margin1')],m.shape_body,
            self.q64,self.prev64,self._cast('collect:com',m.body_com,False),
            *[sc(x) for x in ('body_body_contact_penalty_k','body_body_contact_normal_rho','body_body_contact_material_ke',
            'body_body_contact_material_kd','body_body_contact_material_mu','body_body_contact_tangent_rho','body_body_contact_lambda','body_body_contact_C0')],
            wp.float64(self.rigid_contact_alpha),self.rigid_contact_hard,self.rigid_compliant_alm,wp.float64(self.friction_epsilon),self.static_friction_shapes]
        wp.launch(compute_rigid_contact_forces_fp64,dim=n,inputs=args,outputs=self.collect64,device=self.device)
        for i in (2,3,4):wp.launch(k.lower_vec,dim=n,inputs=[self.collect64[i],self.collect32[i]],device=self.device)
        return (*self.collect32,contacts.rigid_contact_count)
