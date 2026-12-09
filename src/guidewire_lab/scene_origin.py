"""Change the numerical world origin, preserving geometry and world anchors.

Only the runtime session layer is edited. Distances, axes, SI units, material
properties and joint coordinates are unchanged. The option is intended for
micro-contact precision comparisons, not a change in apparatus layout.
"""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf


def rebase_world(stage, origin_m):
    origin = np.asarray(origin_m, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Expected finite world origin in metres')
    if stage.GetEditTarget().GetLayer() != stage.GetSessionLayer():
        raise ValueError('World rebasing requires a runtime session layer')
    cache = UsdGeom.XformCache()
    transforms = []
    anchors = []
    selected = set()
    for prim in stage.Traverse():
        xf = UsdGeom.Xformable(prim)
        if xf:
            parent = prim.GetParent()
            inherited = False
            while parent and not parent.IsPseudoRoot():
                if str(parent.GetPath()) in selected:
                    inherited = True
                    break
                parent = parent.GetParent()
            if not inherited or xf.GetResetXformStack():
                transforms.append((prim, xf.GetLocalTransformation(), cache.GetLocalToWorldTransform(prim)))
                selected.add(str(prim.GetPath()))
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for side in (0, 1):
                rel = joint.GetBody0Rel() if side == 0 else joint.GetBody1Rel()
                if not rel.GetTargets():
                    attr = joint.GetLocalPos0Attr() if side == 0 else joint.GetLocalPos1Attr()
                    value = attr.Get()
                    anchors.append((attr, np.asarray(value if value is not None else [0., 0., 0.], float)))
    shift = Gf.Matrix4d().SetTranslate(Gf.Vec3d(*(-origin)))
    for prim, local, _ in transforms:
        xf = UsdGeom.Xformable(prim)
        reset = xf.GetResetXformStack()
        xf.MakeMatrixXform().Set(local * shift)
        xf.SetResetXformStack(reset)
    for attr, position in anchors:
        attr.Set(Gf.Vec3f(*(position-origin)))
    cache.Clear()
    error = 0.
    for prim, _, before in transforms:
        error = max(error, float(np.max(np.abs(np.asarray(cache.GetLocalToWorldTransform(prim)) - np.asarray(before * shift)))))
    if error > 1e-9:
        raise RuntimeError(f'World origin transform verification failed: {error}')
    return dict(origin_in_source_world_m=origin.tolist(), transformed_roots=[str(p.GetPath()) for p, _, _ in transforms],
                world_joint_anchor_count=len(anchors), max_transform_error=error,
                coordinates='runtime_world = source_world - origin_in_source_world_m')
