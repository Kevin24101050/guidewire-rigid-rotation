import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation
from .rod import add_wire,segment_lengths,endpoint_positions,pin_body,set_initial_polyline,initialize_wire_state,configure_wire_solver

def diagnostic_wire_points(infos,contact_link):
    anchor=next(x for x in infos if x['name']==contact_link)
    v=anchor['vertices_local_m'];center=.5*(v.min(axis=0)+v.max(axis=0))
    eig,vec=np.linalg.eigh(np.cov(v.T));axis=vec[:,np.argmax(eig)]
    pose=anchor['pose'];rotation=Rotation.from_quat(pose[3:])
    direction=rotation.apply(axis);direction/=np.linalg.norm(direction)
    center_world=pose[:3]+rotation.apply(center)
    h=segment_lengths()
    # N elements require N+1 endpoint positions. Legacy experiments mistakenly
    # provided only N positions; do not carry that off-by-one into the runtime.
    return h,center_world-.015*direction+np.cumsum(np.r_[0.,h])[:,None]*direction

class WireRuntime:
    def __init__(self,infos,cfg,initial_points=None):
        self.cfg=cfg;self.dt=1/cfg['exchange_hz']
        if initial_points is None:h,points=diagnostic_wire_points(infos,cfg['contact_link'])
        else:h,points=segment_lengths(),np.asarray(initial_points,float)
        if points.shape!=(len(h)+1,3):raise ValueError('Expected N+1 rod endpoints')
        self.origin_m=np.asarray(cfg.get('newton_origin_m',[0.,0.,0.]),float)
        self.frame_rotation=Rotation.from_quat(cfg.get('newton_frame_quat_xyzw',[0.,0.,0.,1.]))
        self.builder=newton.ModelBuilder(gravity=tuple(self.frame_rotation.inv().apply(np.asarray(cfg['gravity'],float))*1000.))
        placed=self.frame_rotation.inv().apply(points-self.origin_m)
        if cfg.get('use_material_rest_shape'):
            from .material import rest_points
            reference=rest_points(h)
        else:reference=placed
        balanced=cfg.get('balanced_wire_initialization',False)
        if balanced:
            if not cfg.get('use_material_rest_shape'):raise ValueError('Balanced initialization must use the original material rest shape')
            from .placement import rigid_fit
            rotation,fit_error=rigid_fit(reference,placed)
            if fit_error>1e-9:raise ValueError('Balanced initialization cannot remove stress from a deformed wire placement')
            # This geometry is the original natural rod under a proven rigid
            # transform. Construct it directly in the numerical working frame.
            reference=placed
        self.wire=add_wire(self.builder,h,points=reference,uniform=False,pin_root=cfg.get('pin_wire_root',True),collision=True)
        if balanced:self.wire['proven_rigid_rest_placement']=dict(fit_error_m=fit_error)
        elif cfg.get('use_material_rest_shape'):set_initial_polyline(self.builder,self.wire,placed,material_rest_rotation=cfg.get('material_rest_rotation_xyzw'))
        self.h=h;self.initial_points=points
        self.fixture_bodies=[]
        if 'fixture_until_s_m' in cfg:
            s=np.cumsum(h)
            for index,body in enumerate(self.wire['bodies']):
                if s[index]<=cfg['fixture_until_s_m']+1e-9:
                    pin_body(self.builder,body);self.fixture_bodies.append(body)
        if len(self.wire['bodies'])!=len(h):raise RuntimeError('Rod body/segment length count mismatch')
        for i,body in enumerate(self.builder.shape_body):
            if body in self.wire['bodies']:
                self.builder.shape_material_ke[i]=cfg['contact_stiffness_N_m']
                self.builder.shape_material_kd[i]=.02;self.builder.shape_material_kf[i]=2.

    def finalize(self):
        if self.cfg.get('balanced_wire_initialization'):
            from .initialization import configure_precision
            configure_precision()
        builder=self.builder;builder.color();self.model=builder.finalize(device='cuda:0')
        self.model.body_inertia.assign(wp.array(builder.body_inertia,dtype=wp.mat33,device=self.model.device))
        self.model.body_inv_inertia.assign(wp.array(builder.body_inv_inertia,dtype=wp.mat33,device=self.model.device))
        mode=self.cfg.get('wire_solver_mode','legacy');compliant=mode=='compliant'
        solver_type=newton.solvers.SolverVBD
        if self.cfg.get('ideal_clamp_preconditioner'):
            from .ideal_clamp import IdealVBD
            solver_type=IdealVBD
        if self.cfg.get('wire_backend')=='chain':
            from .chain_solver import ChainSolver
            solver_type=ChainSolver
        options={}
        if self.cfg.get("wire_backend")=="chain":
            options.update(linear_backend=self.cfg.get("chain_linear_backend","tiled"),adaptive_force_tolerance_N=self.cfg.get("chain_adaptive_force_tolerance_N",0.),adaptive_torque_tolerance_Nm=self.cfg.get("chain_adaptive_torque_tolerance_Nm",0.),max_step_translation_mm=self.cfg.get("chain_max_step_translation_mm",.1),max_step_angle_rad=self.cfg.get("chain_max_step_angle_rad",.05),jaw_static_friction=self.cfg.get('jaw_static_friction',False))
        if self.cfg.get('contact_conditioning')=='rod_shear':
            options['rigid_contact_k_start']=float(2*np.max(self.wire['gains'][:,1]))
        self.solver=solver_type(self.model,iterations=self.cfg['solver_iterations'],friction_epsilon=self.cfg.get('wire_friction_epsilon_m_s',1e-5)*1000.,rigid_compliant_alm=compliant,rigid_avbd_joint_alpha=0. if mode=='kirchhoff' else None,rigid_avbd_gamma=1. if mode=='kirchhoff' else .999,rigid_contact_hard=self.cfg.get('rigid_contact_hard',True),rigid_body_contact_buffer_size=self.cfg.get('body_contact_slots',8192),**options)
        if mode=='kirchhoff':configure_wire_solver(self.solver,builder)
        self.pipeline=newton.CollisionPipeline(self.model,rigid_contact_max=self.cfg.get('rigid_contact_max',8192),
            broad_phase=self.cfg.get('collision_broad_phase'))
        self.contacts=self.pipeline.contacts();self.a,self.b=self.model.state(),self.model.state();self.control=self.model.control()
        initialize_wire_state(self,self.wire)
        if self.cfg.get('balanced_wire_initialization'):
            from .initialization import balance_rest_state
            balance_rest_state(self)
        self._force_history=wp.clone(self.solver.body_q_prev)
        self._first_step=True

    def advance(self):
        # VBD retains the prior kinematic poses across steps for friction.
        # The newly synchronized proxy pose is NOT that history. Snapshot the
        # same baseline used by the solve, including its first-step rebaseline.
        wp.copy(self._force_history,self.a.body_q if self._first_step else self.solver.body_q_prev)
        self.pipeline.collide(self.a,self.contacts,dt=self.dt)
        if self.cfg.get('wire_cuda_graph') and not self._first_step:
            graphs=getattr(self,'_solver_graphs',None)
            if graphs is None:self._solver_graphs={};graphs=self._solver_graphs
            key=(self.a.body_q.ptr,self.b.body_q.ptr)
            if key not in graphs:
                with wp.ScopedCapture(device=self.model.device) as capture:
                    self.solver.step(self.a,self.b,self.control,self.contacts,self.dt)
                graphs[key]=capture.graph
            wp.capture_launch(graphs[key])
        else:self.solver.step(self.a,self.b,self.control,self.contacts,self.dt)
        result=self.solver.collect_rigid_contact_forces(self.b.body_q,self._force_history,self.contacts,self.dt)
        self._first_step=False
        count=int(result[-1].numpy()[0]);capacity=result[0].shape[0]
        if count>capacity:raise RuntimeError(f'Contact buffer overflow: {count}>{capacity}')
        return tuple(x.numpy()[:count].copy() for x in result[:-1])

    def finish_step(self):self.a,self.b=self.b,self.a
    def endpoints(self):return self.frame_rotation.apply(endpoint_positions(self.a.body_q.numpy(),self.wire))+self.origin_m
