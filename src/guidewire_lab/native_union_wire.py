from .wire.ideal_clamp import IdealClampWire
from .wire_union_contact import remove_hidden_capsule_contacts
import numpy as np
import warp as wp


class UnionContactWire(IdealClampWire):
    """Same Newton integrator with optional capsule-union contact culling."""
    def _substep(self,fraction):
        r=self.r
        if not hasattr(self,'union_tool_shapes'):
            mask=np.zeros(r.model.shape_count,dtype=np.int32)
            for i,name in enumerate(r.model.shape_label):
                if 'TorquerJaw' in name or 'TorquerBore' in name or 'CapBore' in name:mask[i]=1
            self.union_tool_shapes=wp.array(mask,dtype=int,device=r.model.device)
            self.union_half_length=wp.array(np.asarray(r.h,dtype=np.float32)*500.,dtype=float,device=r.model.device)
            self.union_rejected=wp.zeros(1,dtype=int,device=r.model.device)
        wp.copy(self.history,r.solver.body_q_prev)
        from .wire.ideal_clamp import prescribe,restore_anchor_velocity
        wp.launch(prescribe,dim=1,inputs=[self.anchor,self.anchor_mode,self.relative,self.driver,fraction,self.frame_dt,self.dt,r.a.body_q,r.a.body_qd,self.old_v,self.current],device=r.model.device)
        if self.contact_exchange:self.contact_exchange.prescribe(fraction,self.frame_dt)
        if self.contacts_enabled:
            r.pipeline.collide(r.a,r.contacts,dt=self.dt)
            c=r.contacts
            wp.launch(remove_hidden_capsule_contacts,dim=c.rigid_contact_max,inputs=[c.rigid_contact_count,c.rigid_contact_shape0,c.rigid_contact_shape1,
                r.model.shape_body,self.union_tool_shapes,r.a.body_q,c.rigid_contact_point0,c.rigid_contact_point1,c.rigid_contact_normal,
                self.union_half_length,.445,len(self.ids),self.union_rejected],device=r.model.device)
        r.solver.step(r.a,r.b,r.control,r.contacts if self.contacts_enabled else None,self.dt)
        if self.contact_exchange:self.contact_exchange.accumulate(r.b.body_q,self.history,self.dt)
        wp.launch(restore_anchor_velocity,dim=1,inputs=[self.anchor,self.anchor_mode,self.driver,self.relative,self.current,self.frame_dt,r.a.body_qd,r.b.body_qd],device=r.model.device)
        r.a,r.b=r.b,r.a
