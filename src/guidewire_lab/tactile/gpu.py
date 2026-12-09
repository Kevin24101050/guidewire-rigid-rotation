"""Persistent ten-pad ray reader; same capsule query as the validated reader."""
import json
import numpy as np
import warp as wp
from .depth import _ray_capsule


@wp.kernel
def world_taxels(local:wp.array(dtype=wp.vec3),normals:wp.array(dtype=wp.vec3),
                 body_ids:wp.array(dtype=int),poses:wp.array(dtype=wp.transform),
                 centers:wp.array(dtype=wp.vec3),world_centers:wp.array(dtype=wp.vec3),
                 origins:wp.array(dtype=wp.vec3),directions:wp.array(dtype=wp.vec3)):
    i=wp.tid();pad=i//3600;pose=poses[body_ids[pad]]
    origins[i]=wp.transform_point(pose,local[i]);directions[i]=wp.normalize(wp.transform_vector(pose,normals[i]))
    if i%3600==0:world_centers[pad]=wp.transform_point(pose,centers[pad])


@wp.kernel
def live_endpoints(ids:wp.array(dtype=int),h:wp.array(dtype=float),q:wp.array(dtype=wp.transform),
                   world_from_n:wp.transform,points:wp.array(dtype=wp.vec3)):
    i=wp.tid();n=ids.shape[0];p=wp.vec3(0.)
    if i==0:p=wp.transform_point(q[ids[0]],wp.vec3(0.,0.,-.5*h[0]*1000.))*.001
    elif i==n:p=wp.transform_point(q[ids[n-1]],wp.vec3(0.,0.,.5*h[n-1]*1000.))*.001
    else:
        p0=wp.transform_point(q[ids[i-1]],wp.vec3(0.,0.,.5*h[i-1]*1000.))*.001
        p1=wp.transform_point(q[ids[i]],wp.vec3(0.,0.,-.5*h[i]*1000.))*.001
        p=.5*(p0+p1)
    points[i]=wp.transform_point(world_from_n,p)


@wp.kernel
def cull_segments(points:wp.array(dtype=wp.vec3),centers:wp.array(dtype=wp.vec3),radii:wp.array(dtype=float),
                  wire_radius:float,max_distance:float,keep:wp.array2d(dtype=int)):
    p,j=wp.tid();a=points[j];b=points[j+1]
    radius=radii[p]+max_distance+.5*wp.length(b-a)+wire_radius
    keep[p,j]=wp.int32(wp.length(.5*(a+b)-centers[p])<=radius)


@wp.kernel
def cast_taxels(origins:wp.array(dtype=wp.vec3),directions:wp.array(dtype=wp.vec3),
                points:wp.array(dtype=wp.vec3),keep:wp.array2d(dtype=int),radius:float,max_distance:float,
                distance:wp.array(dtype=float),hit:wp.array(dtype=int),counts:wp.array(dtype=int),near:wp.array(dtype=int)):
    i=wp.tid();p=i//3600;best=max_distance+1.e-8
    for j in range(points.shape[0]-1):
        if keep[p,j]!=0:
            t=_ray_capsule(origins[i],directions[i],points[j],points[j+1],radius)
            if t>=0. and t<=max_distance and t<best:best=t
    if best<=max_distance:
        distance[i]=best;hit[i]=1;wp.atomic_add(counts,p,1)
        if best<.001:wp.atomic_add(near,p,1)
    else:distance[i]=0.;hit[i]=0


class GpuTactile:
    def __init__(self,positions_body_m,normals_body,pad_body_ids,pad_names,rod_ids,rod_h,
                 world_from_n=(0.,0.,0.,0.,0.,0.,1.),*,device='cuda:0',wire_radius_m=.000445,max_distance_m=.015):
        xyz=np.asarray(positions_body_m,np.float32);normal=np.asarray(normals_body,np.float32)
        if xyz.shape!=(10,3600,3) or normal.shape!=xyz.shape:raise ValueError('Expected ten 60x60 source arrays')
        if not np.isfinite(xyz).all() or not np.isfinite(normal).all():raise ValueError('Nonfinite source taxel geometry')
        if len(pad_body_ids)!=10 or len(pad_names)!=10:raise ValueError('Expected ten pad bindings')
        self.device=device;self.pad_names=list(pad_names);self.radius=wire_radius_m;self.max_distance=max_distance_m
        self.xyz=wp.array(xyz.reshape(-1,3),dtype=wp.vec3,device=device);self.normals=wp.array(normal.reshape(-1,3),dtype=wp.vec3,device=device)
        self.pad_ids=wp.array(pad_body_ids,dtype=int,device=device);self.centers=wp.array(xyz.mean(1),dtype=wp.vec3,device=device)
        self.radii=wp.array(np.linalg.norm(xyz-xyz.mean(1)[:,None],axis=2).max(1),dtype=float,device=device)
        self.world_centers=wp.empty(10,dtype=wp.vec3,device=device);self.origins=wp.empty(36000,dtype=wp.vec3,device=device);self.directions=wp.empty_like(self.origins)
        self.ids=wp.array(rod_ids,dtype=int,device=device);self.h=wp.array(rod_h,dtype=float,device=device)
        self.points=wp.empty(len(rod_ids)+1,dtype=wp.vec3,device=device);self.keep=wp.empty((10,len(rod_ids)),dtype=int,device=device)
        self.distance=wp.empty(36000,dtype=float,device=device);self.hit=wp.empty(36000,dtype=int,device=device)
        self.counts=wp.zeros(10,dtype=int,device=device);self.near=wp.zeros(10,dtype=int,device=device)
        self.world_from_n=wp.transform(*[wp.vec3(*world_from_n[:3]),wp.quat(*world_from_n[3:])]);self.poses=None;self.updates=0

    @classmethod
    def from_assets(cls,assets,robot,wire):
        pads=json.loads(assets['tactile_bindings'].read_text())['pads'];names=list(robot.body_names)
        with np.load(assets['tactile_surfaces'],allow_pickle=False) as a:
            source_names=a['pad_names'].astype(str).tolist();pad_names=[p['name'] for p in pads]
            if source_names!=pad_names:raise ValueError('Taxel source/binding order mismatch')
            ids=[names.index(p['source_prim_path'].rsplit('/',1)[-1]) for p in pads]
            return cls(a['positions_body_m'],a['frames_body'][:,:,0,:],ids,pad_names,wire.ids,wire.r.h,
                np.r_[wire.r.origin_m,wire.r.frame_rotation.as_quat()],device=str(wire.r.model.device))

    def update(self,body_poses_world_m_xyzw,rod_q_mm_xyzw):
        poses=np.asarray(body_poses_world_m_xyzw,np.float32)
        if self.poses is None:self.poses=wp.array(poses,dtype=wp.transform,device=self.device)
        else:self.poses.assign(poses)
        self.counts.zero_();self.near.zero_()
        wp.launch(world_taxels,dim=36000,inputs=[self.xyz,self.normals,self.pad_ids,self.poses,self.centers,self.world_centers,self.origins,self.directions],device=self.device)
        wp.launch(live_endpoints,dim=self.points.size,inputs=[self.ids,self.h,rod_q_mm_xyzw,self.world_from_n,self.points],device=self.device)
        wp.launch(cull_segments,dim=self.keep.shape,inputs=[self.points,self.world_centers,self.radii,self.radius,self.max_distance,self.keep],device=self.device)
        wp.launch(cast_taxels,dim=36000,inputs=[self.origins,self.directions,self.points,self.keep,self.radius,self.max_distance,self.distance,self.hit,self.counts,self.near],device=self.device)
        self.updates+=1
        return self.counts.numpy(),self.near.numpy()

    def readback(self):
        return dict(pad_names=self.pad_names,distance_along_normal_m=self.distance.numpy().reshape(10,60,60),
                    hit_mask=self.hit.numpy().reshape(10,60,60).astype(bool))
