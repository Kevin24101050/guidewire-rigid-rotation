"""GPU contact accumulation for a rod, static obstacles and PhysX proxies.

Forces are integrated at every Newton substep, not sampled only at the end
of a control frame. The rod's external contact impulse is included in the
ideal-clamp momentum balance; proxy reactions are returned separately.
"""
import numpy as np
import warp as wp
import newton
from scipy.spatial.transform import Rotation


@wp.kernel
def interpolate_proxies(ids:wp.array(dtype=int),old:wp.array(dtype=wp.transform),new:wp.array(dtype=wp.transform),
                        fraction:float,frame_dt:float,q0:wp.array(dtype=wp.transform),q1:wp.array(dtype=wp.transform),
                        v0:wp.array(dtype=wp.spatial_vector),v1:wp.array(dtype=wp.spatial_vector)):
    i=wp.tid();b=ids[i];p0=wp.transform_get_translation(old[i]);p1=wp.transform_get_translation(new[i])
    r0=wp.transform_get_rotation(old[i]);r1=wp.transform_get_rotation(new[i]);delta=r1*wp.quat_inverse(r0)
    if delta[3]<0.:delta=-delta
    axis,angle=wp.quat_to_axis_angle(delta)
    pose=wp.transform(p0+(p1-p0)*fraction,wp.quat_slerp(r0,r1,fraction));vel=wp.spatial_vector((p1-p0)/frame_dt,axis*(angle/frame_dt))
    q0[b]=pose;q1[b]=pose;v0[b]=vel;v1[b]=vel


@wp.func
def is_rod(body:int,mask:wp.array(dtype=int)):
    result=False
    if body>=0:result=mask[body]!=0
    return result


@wp.kernel
def accumulate_contacts(body0:wp.array(dtype=int),body1:wp.array(dtype=int),point0:wp.array(dtype=wp.vec3),
                        point1:wp.array(dtype=wp.vec3),force1:wp.array(dtype=wp.vec3),count:wp.array(dtype=int),
                        shape0:wp.array(dtype=int),shape1:wp.array(dtype=int),
                        rod_mask:wp.array(dtype=int),physical_map:wp.array(dtype=int),com:wp.array(dtype=wp.vec3),dt:float,
                        rod_impulse:wp.array(dtype=wp.float64),proxy_impulse:wp.array2d(dtype=wp.float64),shape_counts:wp.array(dtype=int),stats:wp.array(dtype=int)):
    i=wp.tid();n=count[0]
    if i==0:
        wp.atomic_max(stats,3,n)
        if n>body0.shape[0]:stats[4]=1
    if i<n:
        a=body0[i];b=body1[i];ra=is_rod(a,rod_mask);rb=is_rod(b,rod_mask)
        if ra!=rb:
            f=force1[i];p=point1[i];other=a;other_point=point0[i]
            other_shape=shape0[i]
            if ra:f=-f;p=point0[i];other=b;other_point=point1[i]
            if ra:other_shape=shape1[i]
            wp.atomic_add(shape_counts,other_shape,1)
            torque=wp.cross(p,f);wp.atomic_add(stats,0,1)
            for k in range(3):
                wp.atomic_add(rod_impulse,k,wp.float64(f[k])*wp.float64(dt))
                wp.atomic_add(rod_impulse,k+3,wp.float64(torque[k])*wp.float64(dt))
            physical=-1
            if other>=0:physical=physical_map[other]
            if physical>=0:
                wp.atomic_add(stats,2,1);reaction=-f;moment=wp.cross(other_point-com[physical],reaction)
                for k in range(3):
                    wp.atomic_add(proxy_impulse,physical,k,wp.float64(reaction[k])*wp.float64(dt))
                    wp.atomic_add(proxy_impulse,physical,k+3,wp.float64(moment[k])*wp.float64(dt))
            else:wp.atomic_add(stats,1,1)


class ContactExchange:
    def __init__(self,wire,infos,cfg,physical_body_count):
        self.wire=wire;self.infos=infos;self.cfg=cfg;self.physical_body_count=physical_body_count
        self.proxy_map={};self.proxy_ids=[];builder=wire.builder;inv=wire.frame_rotation.inv()
        for info in infos:
            pose=np.asarray(info['pose']);q=(inv*Rotation.from_quat(pose[3:])).as_quat();p=inv.apply(pose[:3]-wire.origin_m)*1000.
            proxy=builder.add_body(xform=wp.transform(wp.vec3(*p),wp.quat(*q)),mass=0.,is_kinematic=True,label='PhysX_'+info['name'])
            material=newton.ModelBuilder.ShapeConfig(density=0.,mu=float(info.get('contact_mu',cfg.get('proxy_friction',.25))),
                restitution=0.,gap=float(info.get('contact_gap_m',.0002))*1000.,
                ke=float(info.get('contact_stiffness_N_m',cfg.get('contact_stiffness_N_m',400.))),
                kd=float(info.get('contact_damping_N_s_m',.02)),kf=2.,has_shape_collision=True,collision_group=-1)
            if 'box_half_extents_m' in info:
                hx,hy,hz=np.asarray(info['box_half_extents_m'],float)*1000.
                builder.add_shape_box(proxy,hx=float(hx),hy=float(hy),hz=float(hz),cfg=material,label=info['name']+'_box')
            else:
                builder.add_shape_mesh(proxy,mesh=info['mesh'],cfg=material,label=info['name']+'_sdf')
            self.proxy_map[proxy]=info['body_id'];self.proxy_ids.append(proxy)
        self.previous_cpu=self._poses_native(np.array([i['pose'] for i in infos])) if infos else np.empty((0,7),np.float32)

    def _poses_native(self,poses):
        inv=self.wire.frame_rotation.inv()
        return np.column_stack([inv.apply(poses[:,:3]-self.wire.origin_m)*1000.,(inv*Rotation.from_quat(poses[:,3:])).as_quat()]).astype(np.float32)

    def finalize(self,rod_ids):
        m=self.wire.model;dev=m.device;mask=np.zeros(m.body_count,np.int32);mask[rod_ids]=1
        mapping=np.full(m.body_count,-1,np.int32)
        for proxy,body in self.proxy_map.items():mapping[proxy]=body
        self.mask=wp.array(mask,dtype=int,device=dev);self.mapping=wp.array(mapping,dtype=int,device=dev)
        self.ids=wp.array(self.proxy_ids,dtype=int,device=dev)
        self.old=wp.array(self.previous_cpu,dtype=wp.transform,device=dev);self.new=wp.clone(self.old)
        self.com=wp.zeros(self.physical_body_count,dtype=wp.vec3,device=dev)
        self.rod_impulse=wp.zeros(6,dtype=wp.float64,device=dev)
        self.proxy_impulse=wp.zeros((self.physical_body_count,6),dtype=wp.float64,device=dev)
        self.stats=wp.zeros(5,dtype=int,device=dev)
        self.shape_counts=wp.zeros(m.shape_count,dtype=int,device=dev)
        self.latest_stats=np.zeros(5,np.int32);self.latest_proxy_wrenches=np.zeros((self.physical_body_count,6))
        self.total_stats=np.zeros(3,np.int64);self.total_shape_counts=np.zeros(m.shape_count,np.int64);self.maximum_contacts=0;self.maximum_robot_force=0.

    def begin_frame(self,body_poses_world=None,body_com_world=None):
        self.rod_impulse.zero_();self.proxy_impulse.zero_();self.stats.zero_();self.shape_counts.zero_()
        if self.infos:
            if body_poses_world is None or body_com_world is None:raise ValueError('Live PhysX proxy poses and COMs are required')
            poses=np.asarray(body_poses_world)[[i['body_id'] for i in self.infos]];current=self._poses_native(poses)
            self.old.assign(self.previous_cpu);self.new.assign(current);self.previous_cpu=current
            self.com.assign((self.wire.frame_rotation.inv().apply(np.asarray(body_com_world)-self.wire.origin_m)*1000.).astype(np.float32))

    def prescribe(self,fraction,frame_dt):
        if self.proxy_ids:
            r=self.wire;wp.launch(interpolate_proxies,dim=len(self.proxy_ids),inputs=[self.ids,self.old,self.new,fraction,frame_dt,r.a.body_q,r.b.body_q,r.a.body_qd,r.b.body_qd],device=r.model.device)

    def accumulate(self,current,history,dt):
        r=self.wire;values=r.solver.collect_rigid_contact_forces(current,history,r.contacts,dt)
        wp.launch(accumulate_contacts,dim=values[0].shape[0],inputs=[*values[:6],r.contacts.rigid_contact_shape0,r.contacts.rigid_contact_shape1,
            self.mask,self.mapping,self.com,dt,self.rod_impulse,self.proxy_impulse,self.shape_counts,self.stats],device=r.model.device)

    def read_frame(self,frame_dt):
        self.latest_stats=self.stats.numpy();self.maximum_contacts=max(self.maximum_contacts,int(self.latest_stats[3]))
        if self.latest_stats[4]:raise RuntimeError('Newton contact buffer overflow')
        self.total_stats+=self.latest_stats[:3]
        self.total_shape_counts+=self.shape_counts.numpy()
        native=self.proxy_impulse.numpy()/frame_dt;R=self.wire.frame_rotation
        if self.physical_body_count:
            self.latest_proxy_wrenches=np.column_stack([R.apply(native[:,:3]/1000.),R.apply(native[:,3:]/1.e6)])
            self.maximum_robot_force=max(self.maximum_robot_force,float(np.linalg.norm(self.latest_proxy_wrenches[:,:3],axis=1).max()))
        return self.rod_impulse.numpy()/frame_dt

    def report(self):
        records=getattr(self.wire,'environment_shape_records',[]);shape_ids=getattr(self.wire,'environment_shapes',[])
        record_by_shape={int(shape):record for shape,record in zip(shape_ids,records)};shape_info=[]
        for i,count in enumerate(self.total_shape_counts):
            if count:
                record=record_by_shape.get(i,dict(shape_index=i,kind='proxy_or_other'))
                shape_info.append(dict(record,shape_index=i,contact_records=int(count)))
        return dict(robot_collision_links=len(self.proxy_ids),static_shapes=len(getattr(self.wire,'environment_shapes',[])),
            contact_samples=int(self.total_stats[0]),static_contact_samples=int(self.total_stats[1]),robot_contact_samples=int(self.total_stats[2]),
            static_contact_shapes=shape_info,
            maximum_contacts_per_substep=self.maximum_contacts,maximum_robot_feedback_N=self.maximum_robot_force,
            all_substep_impulses_in_clamp_balance=True,proxy_proxy_pairs_disabled=True)
