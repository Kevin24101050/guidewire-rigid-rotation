"""Cap-to-screw-to-four-jaw map ported from the standalone contact bench.

The cap angle is measured from fully open (0) toward tightening (negative).
The screw pitch fixes axial travel. The conical cam closes four finite-friction
jaw pads; Newton resolves pad/wire contact instead of attaching the wire.
The close-stop force target is the 0.3825 N standalone-bench measurement.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class JawState:
    cap_angle_rad: float
    thread_feed_m: float
    close_fraction: float
    jaw_inner_radius_m: float
    target_total_normal_N: float


def evaluate_cap(angle_rad: float, source: dict) -> JawState:
    pitch=float(source['pitch_m'])
    feed=pitch*float(angle_rad)/(2.*math.pi)
    slope=math.tan(math.radians(float(source['cam_half_angle_deg'])))
    cam_gap=float(source['cam_open_radius_at_jaw_m'])-(float(source['jaw_outer_pad_center_radius_m'])+float(source['jaw_outer_pad_radius_m']))
    closure=max(0.,-feed*slope-cam_gap)
    open_inner=float(source['jaw_open_inner_radius_m'])
    # Finite imposed cam displacement, not an angle-to-force lookup: normal
    # load is computed by the solver from pad/rod penetration and compliance.
    inner=max(.00025,open_inner-closure)
    fraction=float(np.clip(closure/max(open_inner-float(source['wire_radius_m']),1.e-9),0.,1.))
    normal=float(source['jaw_count'])*float(source['jaw_compression_stiffness_N_m'])*max(0.,float(source['wire_radius_m'])-inner)
    return JawState(float(angle_rad),feed,fraction,inner,normal)


def tool_pose_to_world(local_pose_m_xyzw, frame_rotation, stage_origin_m=(0.,0.,0.)):
    pose=np.asarray(local_pose_m_xyzw,dtype=float)
    frame_rotation=frame_rotation if isinstance(frame_rotation,Rotation) else Rotation.from_matrix(frame_rotation)
    position=np.asarray(stage_origin_m,dtype=float)+frame_rotation.apply(pose[:3])
    rotation=frame_rotation*Rotation.from_quat(pose[3:])
    return np.r_[position,rotation.as_quat()]


def four_jaw_proxy_poses(tool_pose_world_xyzw, inner_radius_m, *, pad_half_width_m=.00035):
    """World poses of four short rectangular jaw-pad proxies around the shaft."""
    tool=np.asarray(tool_pose_world_xyzw,dtype=float);base=Rotation.from_quat(tool[3:])
    center_radius=float(inner_radius_m)+pad_half_width_m
    poses=[]
    for i in range(4):
        theta=i*math.pi/2.;radial=np.array([math.cos(theta),math.sin(theta),0.])
        position=tool[:3]+base.apply(radial*center_radius)
        orientation=base*Rotation.from_euler('z',theta)
        poses.append(np.r_[position,orientation.as_quat()])
    return np.asarray(poses)


def box_contact_mesh(newton, *, half_extents_m=(.00035,.00025,.00075),device='cuda:0'):
    """Convex SDF pad collision mesh in the pose-local radial/tangential/axial frame."""
    from scipy.spatial import ConvexHull
    extents=np.asarray(half_extents_m,dtype=float)*1000.
    vertices=np.asarray([[x,y,z] for x in (-extents[0],extents[0])
        for y in (-extents[1],extents[1]) for z in (-extents[2],extents[2])],dtype=np.float32)
    hull=ConvexHull(vertices);faces=hull.simplices.copy()
    for i,face in enumerate(faces):
        a,b,c=vertices[face]
        if np.dot(np.cross(b-a,c-a),hull.equations[i,:3])<0:faces[i]=face[[0,2,1]]
    mesh=newton.Mesh(vertices,faces.astype(np.int32),is_solid=True,compute_inertia=False)
    mesh.sdf=mesh.build_sdf(device=device,target_voxel_size=.025,margin=.01,shape_margin=.005,max_resolution=256)
    return mesh


def bore_proxy_poses(tool_pose_world_xyzw, radius_m, sectors=12, z_offset=-.012, half_length=.022, thickness=.0032):
    """Faceted thick-walled hollow tube matching torquer body/cap outer envelope."""
    tool=np.asarray(tool_pose_world_xyzw,float);rotation=Rotation.from_quat(tool[3:])
    thickness=float(thickness);poses=[]
    for j in range(sectors):
        theta=j*2.*math.pi/sectors
        position=tool[:3]+rotation.apply([(radius_m+thickness/2)*math.cos(theta),
            (radius_m+thickness/2)*math.sin(theta),float(z_offset)])
        poses.append(np.r_[position,(rotation*Rotation.from_euler('z',theta)).as_quat()])
    half_extents=[thickness/2,(radius_m+thickness)*math.tan(math.pi/sectors),float(half_length)]
    return np.asarray(poses),half_extents
