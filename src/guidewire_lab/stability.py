"""Read-only second-scale geometry and motion diagnostics for the mainline."""
import numpy as np
from scipy.spatial.transform import Rotation

class StabilityObserver:
    def __init__(self,wire,frame,cfg,out):
        self.wire=wire;self.frame=frame;self.out=out;self.cfg=cfg;self.rows=[];self.previous=None
        self.initial=wire.snapshot()[0].astype(float);self.last_poses=[]
        self.radius=.000445
        self.table=next((x for x in getattr(wire.r,'environment_shape_records',[]) if x['path']=='/Table/Top'),None)
    def sample(self,t,q,v):
        r=self.wire.r;ids=self.wire.ids;q=q.astype(float);v=v.astype(float)
        R=Rotation.from_quat(q[:,3:]);tangent=R.apply(np.tile([0.,0.,1.],(len(ids),1)))
        ends=np.r_[q[:,:3]/1000.-tangent*r.h[:,None]/2,q[:,:3]/1000.+tangent*r.h[:,None]/2]
        gap=(q[1:,:3]-tangent[1:]*r.h[1:,None]*500.)-(q[:-1,:3]+tangent[:-1]*r.h[:-1,None]*500.)
        world_ends=self.frame.apply(ends)
        table_penetration=0.
        if self.table is not None:
            center=np.asarray(self.table['center_world_m']);half=np.asarray(self.table['half_extents_m'])
            table_rotation=Rotation.from_quat(self.table['orientation_world_xyzw'])
            table_local=table_rotation.inv().apply(world_ends-center)
            inside=np.all(abs(table_local[:,:2])<=half[:2],axis=1)
            if np.any(inside):table_penetration=max(0.,float(half[2]+self.radius-table_local[inside,2].min()))
        count=int(r.contacts.rigid_contact_count.numpy()[0]) if self.wire.contacts_enabled else 0
        penetration=0.;penetration_by_shape={}
        if count:
            c=r.contacts;m=r.model;n=min(count,c.rigid_contact_shape0.shape[0]);allq=r.a.body_q.numpy().astype(float)
            shape0=c.rigid_contact_shape0.numpy()[:n];shape1=c.rigid_contact_shape1.numpy()[:n]
            owner=m.shape_body.numpy();b0=np.where(shape0>=0,owner[np.maximum(shape0,0)],-1);b1=np.where(shape1>=0,owner[np.maximum(shape1,0)],-1)
            p0=c.rigid_contact_point0.numpy()[:n].astype(float);p1=c.rigid_contact_point1.numpy()[:n].astype(float)
            for bodies,points in [(b0,p0),(b1,p1)]:
                live=bodies>=0
                if live.any():points[live]=Rotation.from_quat(allq[bodies[live],3:]).apply(points[live])+allq[bodies[live],:3]
            normal=c.rigid_contact_normal.numpy()[:n].astype(float)
            separation=np.sum(normal*(p1-p0),axis=1)-c.rigid_contact_margin0.numpy()[:n]-c.rigid_contact_margin1.numpy()[:n]
            mask=np.isin(b0,ids)^np.isin(b1,ids)
            depth=np.maximum(-separation,0.)/1000.
            if mask.any():penetration=float(depth[mask].max())
            for sid,record in zip(getattr(r,'environment_shapes',[]),getattr(r,'environment_shape_records',[])):
                selected=mask&((shape0==sid)|(shape1==sid))
                if selected.any():penetration_by_shape[record['path']]=float(depth[selected].max())
        mass=r.model.body_mass.numpy()[ids].astype(float);inertia=r.model.body_inertia.numpy()[ids].astype(float)/1e6
        omega_local=R.inv().apply(v[:,3:]);energy=.5*np.sum(mass*np.sum((v[:,:3]/1000.)**2,axis=1))+.5*np.einsum('ni,nij,nj->',omega_local,inertia,omega_local)
        initial_offset=np.linalg.norm(q[:,:3]-self.initial[:,:3],axis=1)/1000.
        row=dict(time_s=float(t),maximum_displacement_from_initial_m=float(initial_offset.max()),tip_displacement_from_initial_m=float(initial_offset[-1]),
            maximum_speed_m_s=float(np.linalg.norm(v[:,:3],axis=1).max()/1000.),mass_weighted_speed_m_s=float(np.sqrt(np.sum(mass*np.sum(v[:,:3]**2,axis=1))/mass.sum())/1000.),
            kinetic_energy_J=float(energy),maximum_joint_endpoint_gap_m=float(np.linalg.norm(gap,axis=1).max()/1000.),
            table_surface_penetration_m=table_penetration,effective_contact_surface_penetration_m=penetration,
            penetration_by_environment_shape_m=penetration_by_shape,collision_candidates=count,finite=bool(np.isfinite(q).all() and np.isfinite(v).all()))
        if self.previous is not None:row['maximum_displacement_since_sample_m']=float(np.linalg.norm(q[:,:3]-self.previous[:,:3],axis=1).max()/1000.)
        if self.wire.balance_diagnostic is not None:row['momentum_balance']=self.wire.balance_diagnostic
        self.rows.append(row);self.last_poses.append((float(t),q.copy()));self.previous=q.copy()
        self.last_poses=[x for x in self.last_poses if t-x[0]<=self.cfg.get('stability_window_s',2.)+1e-8]
        return row
    def finish(self):
        import json
        rows=self.rows;t=rows[-1]['time_s'];window=self.cfg.get('stability_window_s',2.)
        late=[x for x in rows if x['time_s']>=t-window-1e-8]
        first=self.last_poses[0][1]
        drift=max(float(np.linalg.norm(q[:,:3]-first[:,:3],axis=1).max()/1000.) for _,q in self.last_poses)
        checks=dict(states_finite=all(x['finite'] for x in rows),
            final_window_drift_below_1mm=drift<.001,
            final_window_speed_below_10mm_s=max(x['maximum_speed_m_s'] for x in late)<.01,
            final_window_endpoint_gap_below_0_1mm=max(x['maximum_joint_endpoint_gap_m'] for x in late)<.0001,
            effective_surface_overlap_below_0_1mm=max(x['effective_contact_surface_penetration_m'] for x in rows)<.0001,
            table_penetration_below_0_1mm=max(x['table_surface_penetration_m'] for x in rows)<.0001)
        summary=dict(scope='Practical finite-horizon static-environment screen, not absolute force calibration or manipulation validation',
            simulated_duration_s=t,final_window_s=window,final_window_maximum_drift_m=drift,
            final_window_peak_speed_m_s=max(x['maximum_speed_m_s'] for x in late),
            final_window_peak_endpoint_gap_m=max(x['maximum_joint_endpoint_gap_m'] for x in late),
            peak_contact_penetration_m=max(x['effective_contact_surface_penetration_m'] for x in rows),
            peak_table_penetration_m=max(x['table_surface_penetration_m'] for x in rows),
            initial_kinetic_energy_J=rows[0]['kinetic_energy_J'],final_kinetic_energy_J=rows[-1]['kinetic_energy_J'],checks=checks,passed=all(checks.values()),rows=rows)
        (self.out/'stability.json').write_text(json.dumps(summary,indent=2));return {k:v for k,v in summary.items() if k!='rows'}
