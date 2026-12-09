"""USD collision geometry -> Newton body-local SDFs (Kit must be running)."""
import numpy as np
import newton
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom,UsdPhysics

def convex_surface(local):
    """Return a closed convex surface with every face oriented outwards."""
    hull=ConvexHull(local)
    faces=hull.simplices.copy()
    a,b,c=local[faces[:,0]],local[faces[:,1]],local[faces[:,2]]
    flip=np.sum(np.cross(b-a,c-a)*hull.equations[:,:3],axis=1)<0
    faces[flip]=faces[flip][:,[0,2,1]]
    remap={int(old):i for i,old in enumerate(hull.vertices)}
    return local[hull.vertices],np.asarray([[remap[int(v)] for v in face] for face in faces],np.int32),int(flip.sum())

def build_link_colliders(stage,robot,cfg):
    names=list(robot.body_names)
    link_names=[n for side in cfg['sides'] for n in (['Base_'+side]+[f'Link{i}_{side}' for i in range(1,8)])]
    link_infos=[]
    for link_name in link_names:
        body_id=next(i for i,n in enumerate(names) if n.endswith(link_name))
        side=link_name[-1]
        prim_path=f'/marvin/Geometry/base_link/Base_{side}' + ''.join(f'/Link{i}_{side}' for i in range(1,int(link_name[4])+1)) if link_name.startswith('Link') else f'/marvin/Geometry/base_link/Base_{side}'
        mesh_prim=stage.GetPrimAtPath(prim_path+'/DynamicsCollisionConvex')
        if not mesh_prim or not mesh_prim.IsValid():raise RuntimeError('missing convex collision mesh '+prim_path)
        mesh_usd=UsdGeom.Mesh(mesh_prim);vertices=np.asarray(mesh_usd.GetPointsAttr().Get(),dtype=np.float32)*1000.;indices=np.asarray(mesh_usd.GetFaceVertexIndicesAttr().Get(),dtype=np.int32)
        mesh=newton.Mesh(vertices,indices,is_solid=True,compute_inertia=False)
        mesh.sdf=mesh.build_sdf(device='cuda:0',target_voxel_size=cfg['arm_voxel_mm'],margin=1.0,shape_margin=.2)
        pose=robot.data.body_link_pose_w.torch[0,body_id].cpu().numpy().copy()
        link_infos.append({'name':link_name,'body_id':body_id,'path':prim_path,'mesh':mesh,'pose':pose,'vertices_local_m':vertices.astype(float)/1000.})
    # Map every existing hand collision mesh under its nearest RigidBodyAPI link.
    xcache=UsdGeom.XformCache();hand_infos=[]
    for hand_root in (['/marvin/wujihand','/marvin/wujihand_left'] if cfg['hands'] else []):
        for body_prim in Usd.PrimRange(stage.GetPrimAtPath(hand_root),Usd.TraverseInstanceProxies()):
            if not body_prim.HasAPI(UsdPhysics.RigidBodyAPI):continue
            body_path=str(body_prim.GetPath());body_name=body_prim.GetName()
            body_id=next(i for i,n in enumerate(names) if n.endswith(body_name))
            body_world=np.asarray(xcache.GetLocalToWorldTransform(body_prim),dtype=float)
            inverse=np.linalg.inv(body_world);collected=[]
            for mesh_prim in Usd.PrimRange(body_prim,Usd.TraverseInstanceProxies()):
                if not mesh_prim.IsA(UsdGeom.Mesh) or not mesh_prim.HasAPI(UsdPhysics.CollisionAPI):continue
                owner=mesh_prim.GetParent()
                while owner and owner.IsValid() and not owner.HasAPI(UsdPhysics.RigidBodyAPI):owner=owner.GetParent()
                if not owner or owner.GetPath()!=body_prim.GetPath():continue
                m=UsdGeom.Mesh(mesh_prim);points=np.asarray(m.GetPointsAttr().Get(),dtype=float);tri=np.asarray(m.GetFaceVertexIndicesAttr().Get(),dtype=np.int32)
                if not len(points) or len(tri)<3:continue
                mat=np.asarray(xcache.GetLocalToWorldTransform(mesh_prim),dtype=float)@inverse
                local=(np.c_[points,np.ones(len(points))]@mat)[:,:3]
                collected.append((local,tri,str(mesh_prim.GetPath())))
            if not collected:continue
            # One collision mesh is expected per link in the imported WujiHand USD.
            local,tri,mesh_path=collected[0]
            local,tri,flipped=convex_surface(local)
            mesh=newton.Mesh(local*1000.,tri,is_solid=True,compute_inertia=False)
            voxel_mm=cfg['tip_voxel_mm'] if 'tip' in body_name else cfg['arm_voxel_mm']
            mesh.sdf=mesh.build_sdf(device='cuda:0',target_voxel_size=voxel_mm,margin=1.,shape_margin=.2,max_resolution=256)
            pose=robot.data.body_link_pose_w.torch[0,body_id].cpu().numpy().copy()
            hand_infos.append({'name':body_name,'body_id':body_id,'path':body_path,'mesh':mesh,'pose':pose,'voxel_mm':voxel_mm,'source_mesh':mesh_path,'vertices_local_m':local,'outward_faces_repaired':flipped})
    return link_infos+hand_infos
