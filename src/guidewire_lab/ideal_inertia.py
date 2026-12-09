"""Inertial Robin partition for the minimum fixture's two active shaft DOFs.

M_r*a = actuator + (F_other - M_wire*a_previous) is recast as
(M_r+M_wire)*a = actuator + F_other. Native PhysX handles the added inertia
implicitly; the previously accounted inertial wrench is added back to the
explicit residual. This is solver conditioning, not a source-asset edit.
"""
import numpy as np
from scipy.spatial.transform import Rotation

def wire_spatial_inertia(q_mm,mass,inertia_mm,tool_pose_m,tool_com_local_m):
    rotation=Rotation.from_quat(tool_pose_m[3:]);com=tool_pose_m[:3]+rotation.apply(tool_com_local_m)
    position=np.asarray(q_mm[:,:3],float)/1000.-com
    R=Rotation.from_quat(q_mm[:,3:]).as_matrix()
    intrinsic=np.einsum('nij,njk,nlk->nil',R,inertia_mm,R).sum(0)/1e6
    return intrinsic+np.eye(3)*np.sum(mass*np.sum(position*position,axis=1))-np.einsum('n,ni,nj->ij',mass,position,position)

def residual_wrench(wrench,wire_mass,axis_inertia,linear_acceleration,angular_acceleration):
    result=np.asarray(wrench,float).copy()
    result[2]+=wire_mass*linear_acceleration
    result[5]+=axis_inertia*angular_acceleration
    return result
