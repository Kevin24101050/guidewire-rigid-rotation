"""Representative coated guidewire, SI input/output; Newton 1.6.1 rod/VBD.

Internal units: mm, kg, s. The default Kirchhoff approximation constrains
stretch/shear and retains physical EI/GJ. It is not a superelastic NiTi law.
"""
from pathlib import Path
import json
import math
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
LENGTH_SCALE = 1000.0
MASS_SCALE = 1.0
FORCE_SCALE = MASS_SCALE * LENGTH_SCALE
TORQUE_SCALE = FORCE_SCALE * LENGTH_SCALE
from .material import (
    CONFIG, section, segment_lengths, rest_points, integrate_compliance,
    config_sha256, write_parameters,
)


def pin_body(builder, b):
    builder.body_mass[b] = 0.
    builder.body_inv_mass[b] = 0.
    builder.body_inertia[b] = wp.mat33(0.)
    builder.body_inv_inertia[b] = wp.mat33(0.)


def add_wire(builder, h, points=None, *, material_s=None, scale=1., uniform=False,
             collision=True, label='Guidewire', pin_root=True):
    """Build rod at stress-free geometry. Caller may set initial state afterwards."""
    h = np.asarray(h, dtype=float)
    ss = np.r_[0., np.cumsum(h)]
    if points is None:
        points = np.c_[ss, np.zeros((len(ss), 2))]
    rod = newton.Rod(points=np.asarray(points)*LENGTH_SCALE,
                     radius=CONFIG['outer_diameter_m']/2*LENGTH_SCALE)
    shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=1000*MASS_SCALE/LENGTH_SCALE**3, mu=CONFIG['contact']['wet_coulomb_mu'],
        restitution=0., gap=CONFIG['contact']['gap_m']*LENGTH_SCALE,
        ke=CONFIG['contact']['normal_stiffness_N_m']*MASS_SCALE,
        kd=CONFIG['contact']['normal_damping_N_s_m']*MASS_SCALE,
        kf=CONFIG['contact']['tangential_stiffness_N_m']*MASS_SCALE,
        has_shape_collision=collision)
    bodies, joints = builder.add_rod(
        rod=rod, cfg=shape_cfg, stretch_stiffness=1., shear_stiffness=1.,
        bend_stiffness=1., twist_stiffness=1., label=label,
        body_frame_origin='com')
    bodies, joints = list(bodies), list(joints)
    mids = .5*(ss[:-1]+ss[1:]) if material_s is None else np.asarray(material_s)
    sec = section(mids, scale=scale, uniform=uniform)
    if not np.allclose(np.diff(mids), .5*(h[:-1]+h[1:])):
        raise ValueError('Material coordinates must follow the contiguous rod elements')
    # Each joint represents the interval between adjacent element centers.
    # Integrate compliance through the taper instead of using midpoint EI.
    modes = ('EA_N', 'kGA_N', 'EI_Nm2', 'GJ_Nm2')
    compliance = {key: integrate_compliance(mids[:-1], mids[1:], key,
                    scale=scale, uniform=uniform) for key in modes}
    # Exact cylindrical composite mass/inertia, excluding capsule cap overlap.
    for i, b in enumerate(bodies):
        mass = float(sec['linear_density_kg_m'][i]*h[i]*MASS_SCALE)
        izz = float(sec['polar_mass_per_length_kg_m'][i]*h[i]*MASS_SCALE*LENGTH_SCALE**2)
        ixx = mass*(h[i]*LENGTH_SCALE)**2/12 + izz/2
        builder.body_mass[b] = mass
        builder.body_inv_mass[b] = 1/mass
        builder.body_inertia[b] = wp.mat33(ixx,0,0,0,ixx,0,0,0,izz)
        builder.body_inv_inertia[b] = wp.mat33(1/ixx,0,0,0,1/ixx,0,0,0,1/izz)
    gains = []
    for i, j in enumerate(joints):
        ks = []
        for key, unit in [('EA_N', MASS_SCALE), ('kGA_N', MASS_SCALE),
                          ('EI_Nm2', TORQUE_SCALE), ('GJ_Nm2', TORQUE_SCALE)]:
            k_si = 1/compliance[key][i]
            ks.append(float(k_si*unit))
        start = builder.joint_qd_start[j]
        assert builder.joint_dof_dim[j] == (2,2), 'Newton rod slot layout changed'
        for slot, k in enumerate(ks):
            builder.joint_target_ke[start+slot] = k
            builder.joint_target_kd[start+slot] = k*CONFIG['kelvin_voigt_time_s']
        gains.append(ks)
    if pin_root:
        pin_body(builder, bodies[0])
    return {'bodies': bodies, 'joints': joints, 'h': h, 'section': sec,
            'gains': np.asarray(gains), 'rest_quats': rod.quaternions.copy(),
            'rest_points_si':np.asarray(points,float).copy(),
            'material_s': mids, 'compliance_SI': compliance}


def set_initial_polyline(builder, wire, points_si,material_rest_rotation=None):
    p = np.asarray(points_si, float)
    rod = newton.Rod(points=p*LENGTH_SCALE,
                     radius=CONFIG['outer_diameter_m']/2*LENGTH_SCALE)
    reference=wire['rest_points_si'];a=reference-reference.mean(0);b=p-p.mean(0)
    u,s,vt=np.linalg.svd(a.T@b);matrix=vt.T@u.T
    if np.linalg.det(matrix)<0:vt[-1]*=-1;matrix=vt.T@u.T
    rigid=Rotation.from_matrix(matrix);error=float(np.linalg.norm(rigid.apply(a)-b,axis=1).max())
    frames=Rotation.from_quat(rod.quaternions)
    if error<1e-9:
        # A rigid placement preserves the existing material directors exactly.
        # Rebuilding them from rounded world positions changes intrinsic bend
        # clocking and even breaks translation invariance of a curved rod.
        frames=rigid*Rotation.from_quat(wire['rest_quats'])
        frame_source='rigidly_transported_reference';clocking=0.
    elif material_rest_rotation is not None:
        target=Rotation.from_quat(material_rest_rotation)*Rotation.from_quat(wire['rest_quats'][0])
        t0=target.apply([0.,0.,1.]);t1=frames[0].apply([0.,0.,1.])
        transport=Rotation.align_vectors(t1[None,:],t0[None,:])[0];target=transport*target
        difference=(frames[0].inv()*target).as_quat();clocking=float(2*np.arctan2(difference[2],difference[3]))
        frames=frames*Rotation.from_rotvec([0.,0.,clocking]);frame_source='transported_material_clocking'
    else:frame_source='polyline_frames';clocking=0.
    wire['placement_frame_report']=dict(source=frame_source,rigid_fit_error_m=error,clocking_adjustment_rad=clocking)
    wire['initial_poses']=np.column_stack([.5*(p[:-1]+p[1:])*LENGTH_SCALE,frames.as_quat()])
    # Keep wire['rest_quats'] from the straight material reference generated by
    # add_wire(). A coiled placement is a deformed initial condition; it is not
    # a zero-stress intrinsic shape. EI(s)/GJ(s), fixtures, and contacts must
    # determine the resulting bent state.
    # Keep prescribed kinematic poses in the model; restore intrinsic curvature
    # from reference frames explicitly after SolverVBD initializes its cache.
    for i,b in enumerate(wire['bodies']):
        x=wire['initial_poses'][i]
        builder.body_q[b]=wp.transform(wp.vec3(*x[:3]),wp.quat(*x[3:]))


def initialize_wire_state(stepper, wire):
    if 'initial_poses' not in wire:return
    from newton._src.solvers.vbd.rigid_vbd_kernels import init_rod_rest_bend_twist
    ref=stepper.model.body_q.numpy()
    if wire.get('placement_frame_report',{}).get('source')=='rigidly_transported_reference':
        # Cache the identical intrinsic shape in its placed frame. This avoids
        # subtracting invariants computed from separately rounded rotations.
        ref[wire['bodies'],3:]=wire['initial_poses'][:,3:]
    else:
        ref[wire['bodies'],3:]=wire['rest_quats']
    ref_wp=wp.array(ref,dtype=wp.transform,device=stepper.model.device)
    wp.launch(init_rod_rest_bend_twist,dim=stepper.model.joint_count,
        inputs=[stepper.model.joint_type,stepper.model.joint_parent,stepper.model.joint_child,
                stepper.model.joint_X_p,stepper.model.joint_X_c,ref_wp],
        outputs=[stepper.solver.joint_rod_rest_kb_local,stepper.solver.joint_rod_rest_twist],
        device=stepper.model.device)
    for state in [stepper.a,stepper.b]:
        q=state.body_q.numpy();q[wire['bodies']]=wire['initial_poses'];state.body_q.assign(q)
        state.body_qd.zero_()


def endpoint_positions(body_q, wire):
    poses = np.asarray(body_q)[wire['bodies']]
    tangent = Rotation.from_quat(poses[:,3:]).apply(np.tile([0.,0.,1.], (len(poses),1)))
    starts = poses[:,:3]/LENGTH_SCALE - tangent*wire['h'][:,None]/2
    ends = poses[:,:3]/LENGTH_SCALE + tangent*wire['h'][:,None]/2
    return np.vstack([starts[0], .5*(ends[:-1]+starts[1:]), ends[-1]])


def configure_wire_solver(solver,builder):
    """Apply the existing material file's Kirchhoff/AL configuration."""
    if CONFIG['solver']['rod_formulation']!='kirchhoff':return
    starts=solver.joint_constraint_start.numpy()
    penalty=solver.joint_penalty_k.numpy();damping=solver.joint_penalty_kd.numpy()
    for j,kind in enumerate(builder.joint_type):
        if kind!=newton.JointType.ROD:continue
        solver.set_joint_constraint_mode(j,True,slot=0)
        solver.set_joint_constraint_mode(j,True,slot=1)
        hp=np.linalg.norm(np.asarray(builder.joint_X_p[j])[:3])
        hc=np.linalg.norm(np.asarray(builder.joint_X_c[j])[:3])
        metric=CONFIG['solver']['constraint_AL_metric_N']/((hp+hc)/LENGTH_SCALE)
        penalty[starts[j]:starts[j]+2]=metric*MASS_SCALE
        damping[starts[j]:starts[j]+2]=0.
    solver.joint_penalty_k.assign(penalty)
    solver.joint_penalty_k_min.assign(penalty)
    solver.joint_penalty_kd.assign(damping)


class RodStepper:
    def __init__(self, builder, iterations=None, collision=False, substeps=None,
                 dt=None, compliant_alm=None, capture_graph=True):
        builder.color()
        self.model = builder.finalize(device='cuda:0')
        # Newton 1.6.1's inertia validator inflates eigenvalues below 1e-10
        # kg*m^2 by approximately 1e-6. These analytical rod section inertias
        # are physically valid at sub-mm scale. Restore them after validating
        # all geometry/topology, rather than accepting artificial heavy rotors.
        for i,(mass,inertia) in enumerate(zip(builder.body_mass,builder.body_inertia)):
            eig=np.linalg.eigvalsh(np.array(inertia).reshape(3,3).astype(float))
            assert mass>=0 and np.isfinite(eig).all()
            if mass>0: assert eig.min()>0 and eig[0]+eig[1]>=eig[2]*(1-1e-5)
        self.model.body_inertia.assign(wp.array(builder.body_inertia,dtype=wp.mat33,device=self.model.device))
        self.model.body_inv_inertia.assign(wp.array(builder.body_inv_inertia,dtype=wp.mat33,device=self.model.device))
        kirchhoff = CONFIG['solver']['rod_formulation'] == 'kirchhoff'
        self.solver = newton.solvers.SolverVBD(
            self.model, iterations=iterations or CONFIG['solver']['iterations'],
            friction_epsilon=.01, rigid_compliant_alm=(False if kirchhoff else
                (CONFIG['solver']['rigid_compliant_alm'] if compliant_alm is None else compliant_alm)),
            rigid_avbd_joint_alpha=0., rigid_avbd_gamma=1.,
            rigid_body_contact_buffer_size=256)
        configure_wire_solver(self.solver,builder)
        self.a, self.b = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.wrench_np = np.zeros((self.model.body_count, 6), np.float32)
        self.wrench = wp.array(self.wrench_np, dtype=wp.spatial_vector, device=self.model.device)
        self.collision = collision
        self.substeps = CONFIG['solver']['substeps'] if substeps is None else substeps
        self.dt = CONFIG['solver']['dt_s'] if dt is None else dt
        if self.substeps < 2 or self.substeps % 2 or self.dt <= 0:
            raise ValueError('Graph capture requires positive dt and an even substep count')
        self.contacts = self.model.contacts() if collision else None
        # Compile kernels before capture; reset both states afterwards.
        self._substep()
        self.a, self.b = self.model.state(), self.model.state()
        self.graph=None
        if capture_graph:
            with wp.ScopedCapture(device=self.model.device) as capture:
                for _ in range(self.substeps): self._substep()
            self.graph = capture.graph

    def _substep(self):
        self.a.clear_forces()
        wp.copy(self.a.body_f, self.wrench)
        if self.collision:
            self.model.collide(self.a, self.contacts)
        self.solver.step(self.a, self.b, self.control, self.contacts, self.dt)
        self.a, self.b = self.b, self.a

    def step(self):
        self.wrench.assign(self.wrench_np)
        wp.capture_launch(self.graph)


if __name__ == '__main__':
    print(json.dumps(write_parameters(), indent=2))
