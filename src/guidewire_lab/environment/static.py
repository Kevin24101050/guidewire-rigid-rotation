"""Actual composed USD table/vessel colliders -> Newton static obstacles."""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom

def triangles(mesh):
    indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),np.int32);faces=[];offset=0
    for n in mesh.GetFaceVertexCountsAttr().Get():
        for j in range(1,n-1):faces.append([indices[offset],indices[offset+j],indices[offset+j+1]])
        offset+=n
    return np.asarray(faces,np.int32)

def add_environment(stage,wire,cfg,only_paths=None,exclude_paths=None):
    import newton,warp as wp
    from pxr import Usd
    cache=UsdGeom.XformCache();paths=['/Table/Top','/Table/Leg0','/Table/Leg1','/Table/Leg2','/Table/Leg3','/ValidationFloor']
    vessel=stage.GetPrimAtPath('/LongBench/Vessel/Colliders')
    paths.extend(str(p.GetPath()) for p in Usd.PrimRange(vessel) if p.IsA(UsdGeom.Gprim))
    if only_paths is not None:paths=[p for p in paths if p in only_paths]
    if exclude_paths is not None:paths=[p for p in paths if p not in set(exclude_paths)]
    config=newton.ModelBuilder.ShapeConfig(density=0.,mu=cfg.get('environment_mu',.05),
        gap=.05,ke=cfg['contact_stiffness_N_m'],kd=.02,kf=2.,restitution=0.,collision_group=-1)
    records=[];shapes=[]
    for path in paths:
        p=stage.GetPrimAtPath(path)
        if not p or not p.IsValid():continue
        t=np.asarray(cache.GetLocalToWorldTransform(p));linear=t[:3,:3].T
        if p.IsA(UsdGeom.Cube):
            scales=np.linalg.norm(linear,axis=0);world_r=Rotation.from_matrix(linear/scales)
            r=wire.frame_rotation.inv()*world_r;center=wire.frame_rotation.inv().apply(t[3,:3]-wire.origin_m)*1000.
            half=scales*float(UsdGeom.Cube(p).GetSizeAttr().Get())*500.
            sid=wire.builder.add_shape_box(-1,xform=wp.transform(wp.vec3(*center),wp.quat(*r.as_quat())),hx=float(half[0]),hy=float(half[1]),hz=float(half[2]),cfg=config,label=path)
            record=dict(path=path,kind='box',center_world_m=t[3,:3].tolist(),half_extents_m=(half/1000).tolist(),orientation_world_xyzw=world_r.as_quat().tolist())
        elif p.IsA(UsdGeom.Mesh):
            mesh=UsdGeom.Mesh(p);v=np.asarray(mesh.GetPointsAttr().Get(),float);f=triangles(mesh)
            world=(np.c_[v,np.ones(len(v))]@t)[:,:3]
            local=wire.frame_rotation.inv().apply(world-wire.origin_m)*1000.
            # Preserve the non-convex wall and channel opening. Triangle collision
            # is used directly, without filling the wall with one convex hull.
            geometry=newton.Mesh(local.astype(np.float32),f.ravel(),is_solid=True,compute_inertia=False)
            sid=wire.builder.add_shape_mesh(-1,mesh=geometry,cfg=config,label=path)
            record=dict(path=path,kind='triangle_mesh',vertices=len(v),triangles=len(f),world_bounds_m=[world.min(0).tolist(),world.max(0).tolist()])
        else:raise ValueError('Unsupported environment collider '+path)
        shapes.append(sid);records.append(record)
    wire.environment_shapes=shapes
    wire.environment_shape_records=records
    return records
