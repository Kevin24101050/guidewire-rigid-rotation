"""Balance a proven, rigidly placed natural rod at float32 arithmetic precision.

No forces, material coefficients or post-initialization states are prescribed.
This opt-in path is restricted to a stress-free placement, checked by the caller.
"""
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation
from newton._src.solvers.vbd import rigid_vbd_kernels

wp.set_module_options({'fuse_fp':False})

def configure_precision():
    # Cancellation in equal quaternion products must agree with initialization.
    # Runtime compiler option only: the installed Newton source is unchanged.
    wp.set_module_options({'fuse_fp':False},module=rigid_vbd_kernels)

@wp.kernel
def _normalize_candidates(q:wp.array(dtype=wp.quat),out:wp.array(dtype=wp.quat)):
    i=wp.tid();out[i]=wp.normalize(q[i])

@wp.kernel
def _reconcile_anchors(q:wp.array(dtype=wp.transform),ids:wp.array(dtype=int),
        parents:wp.array(dtype=int),children:wp.array(dtype=int),
        xp:wp.array(dtype=wp.transform),xc:wp.array(dtype=wp.transform),gap:wp.array(dtype=wp.vec3)):
    i=wp.tid();j=ids[i];p=q[parents[j]];c=q[children[j]];a=xp[j];b=xc[j]
    for k in range(32):
        d=wp.transform_get_translation(p*a)-wp.transform_get_translation(c*b)
        if k%2==0:
            b=wp.transform(wp.transform_get_translation(b)+wp.quat_rotate_inv(wp.transform_get_rotation(c),d),wp.transform_get_rotation(b))
        else:
            a=wp.transform(wp.transform_get_translation(a)-wp.quat_rotate_inv(wp.transform_get_rotation(p),d),wp.transform_get_rotation(a))
    xp[j]=a;xc[j]=b
    gap[i]=wp.transform_get_translation(p*a)-wp.transform_get_translation(c*b)

def balance_rest_state(runtime):
    r=runtime;wire=r.wire;ids=np.asarray(wire['bodies']);model=r.model
    if not wire.get('proven_rigid_rest_placement'):
        raise ValueError('Balanced initialization requires a proven rigid placement of the material rest shape')
    poses=r.a.body_q.numpy();before=poses[ids,3:].copy();candidates=[]
    for value in before:
        arr=[];component=int(np.argmax(abs(value[:3])))
        for ds in range(-6,7):
            for dw in range(-6,7):
                candidate=value.copy()
                for comp,offset in [(component,ds),(3,dw)]:
                    for _ in range(abs(offset)):
                        candidate[comp]=np.nextafter(candidate[comp],np.float32(np.inf if offset>0 else -np.inf))
                arr.append(candidate)
        candidates.append(arr)
    candidates=np.asarray(candidates,np.float32);flat=candidates.reshape(-1,4)
    output=wp.empty(len(flat),dtype=wp.quat,device=model.device)
    wp.launch(_normalize_candidates,dim=len(flat),
        inputs=[wp.array(flat,dtype=wp.quat,device=model.device)],outputs=[output],device=model.device)
    stable=np.all(output.numpy().reshape(candidates.shape)==candidates,axis=2)
    for i,body in enumerate(ids):
        valid=np.flatnonzero(stable[i])
        if not len(valid):raise RuntimeError(f'No neighboring quaternion normalization fixed point for rod element {i}')
        distances=np.linalg.norm(candidates[i,valid]-before[i],axis=1)
        poses[body,3:]=candidates[i,valid[distances.argmin()]]
    angle=(Rotation.from_quat(poses[ids,3:])*Rotation.from_quat(before).inv()).magnitude()
    if angle.max()>1e-5:raise RuntimeError('Quaternion balancing exceeded the initialization precision screen')
    for state in (r.a,r.b):state.body_q.assign(poses)
    model.body_q.assign(poses)
    xp0=model.joint_X_p.numpy();xc0=model.joint_X_c.numpy()
    joints=np.asarray(wire['joints']);gap=wp.zeros(len(joints),dtype=wp.vec3,device=model.device)
    wp.launch(_reconcile_anchors,dim=len(joints),inputs=[r.a.body_q,
        wp.array(joints,dtype=int,device=model.device),model.joint_parent,model.joint_child,
        model.joint_X_p,model.joint_X_c],outputs=[gap],device=model.device)
    maxgap=float(np.linalg.norm(gap.numpy(),axis=1).max())
    changes_p=np.linalg.norm(model.joint_X_p.numpy()[joints,:3]-xp0[joints,:3],axis=1)/1000.
    changes_c=np.linalg.norm(model.joint_X_c.numpy()[joints,:3]-xc0[joints,:3],axis=1)/1000.
    changes=np.r_[changes_p,changes_c]
    parents=model.joint_parent.numpy()[joints];children=model.joint_child.numpy()[joints]
    # An absolute 100 nm bound is smaller than two float32 ulps far from the
    # origin. Bound each adjustment by the actual representation resolution of
    # its two poses and anchors, rather than loosening a physical parameter.
    resolution=sum(np.spacing(np.abs(x).astype(np.float32)).astype(float) for x in
        [poses[parents,:3],poses[children,:3],xp0[joints,:3],xc0[joints,:3]])
    budgets=2*np.linalg.norm(resolution,axis=1)/1000.
    if maxgap!=0. or np.any(np.maximum(changes_p,changes_c)>budgets):
        raise RuntimeError(f'Unable to balance rod anchors within precision bounds: gap={maxgap} mm, correction={changes.max()} m')
    wp.launch(rigid_vbd_kernels.init_rod_rest_bend_twist,dim=model.joint_count,
        inputs=[model.joint_type,model.joint_parent,model.joint_child,model.joint_X_p,model.joint_X_c,r.a.body_q],
        outputs=[r.solver.joint_rod_rest_kb_local,r.solver.joint_rod_rest_twist],device=model.device)
    wire['rest_initialization_report']=dict(
        method='native_quaternion_fixed_points_and_coincident_rest_anchors',
        proven_rigid_rest_fit_error_m=wire['proven_rigid_rest_placement']['fit_error_m'],
        normalized_fixed_point_quaternions=len(ids),max_quaternion_adjustment_rad=float(angle.max()),
        max_anchor_adjustment_m=float(changes.max()),max_initial_anchor_gap_m=maxgap/1000.,
        max_anchor_roundoff_budget_m=float(budgets.max()),
        material_coefficients_changed=False,state_projection_during_simulation=False,
        native_kernel_fma_fusion=False)
    return wire['rest_initialization_report']
