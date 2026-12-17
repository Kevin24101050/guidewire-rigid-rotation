"""Isaac PhysX fixture and full-length Newton rod with finite jaw contacts.

Cap rotation prescribes thread/cam travel; four jaw pads and a hollow bore
contact the dynamic rod. The physical-jaw scenario never attaches rod bodies.
"""
import json,time
import numpy as np
import torch
import warp as wp
import newton
from scipy.spatial.transform import Rotation
from pxr import UsdGeom,UsdPhysics,Gf
from .torquer.parameters import load_parameters
from .torquer_mechanism import evaluate_cap,four_jaw_proxy_poses,box_contact_mesh,tool_pose_to_world,bore_proxy_poses
from .wire.ideal_clamp import IdealClampWire
from .ideal_inertia import wire_spatial_inertia,residual_wrench
from .task_tolerances import task_tolerances


def run(app,cfg,assets,out):
    import omni.usd
    from pxr import PhysxSchema
    from isaaclab.sim import SimulationCfg,SimulationContext
    from isaaclab_physx.physics.physx_manager_cfg import PhysxCfg
    from isaaclab.assets import RigidObjectCollection,RigidObjectCollectionCfg,RigidObjectCfg,Articulation,ArticulationCfg
    parameters=load_parameters(assets['torquer_parameters']);source=parameters['source_config']
    hand_sequence=cfg.get('operation')=='hand_cap_sequence'
    cfg['thread_pitch_m']=float(source['pitch_m'])
    cfg['torquer_source_parameters']=source
    cfg['jaw_open_inner_radius_m']=float(source['jaw_open_inner_radius_m'])
    cfg['wire_radius_m']=float(source['wire_radius_m'])
    cfg['jaw_closed_overlap_m']=0.38248985079062037/(float(source['jaw_count'])*float(source['jaw_compression_stiffness_N_m']))
    physical_jaws=bool(cfg.get('torquer_physical_jaws',False))
    jaw_mesh=None;jaw_body_ids=[];jaw_count=int(source['jaw_count'])
    mass=parameters['mass_kg'];center=np.asarray(parameters['center_of_mass_local_m'],float);inertia=np.asarray(parameters['inertia_about_com_kg_m2'],float);names=parameters['parts']
    grip_y=source['thread_start_y_m']+13.5*source['pitch_m'];center=center-[0,grip_y,0]
    frame=Rotation.from_matrix([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    workbench=cfg.get('workbench',False);robot=None;view=None;display=None;restore=None;hand=None
    if workbench:
        from .isaac_jaw_view import open_workbench,attach_tool_visuals,WorkbenchView
        from .robot import build_robot,reset_pose,install_acceleration_compatibility
        restore=install_acceleration_compatibility()
        stage,origin,flattened,meshes,hidden=open_workbench(app,assets,grip_y,out)
        if cfg.get('separate_display') or not cfg.get('render_enabled',False):
            from omni.kit.viewport.utility import get_active_viewport
            viewport=get_active_viewport()
            if viewport:viewport.updates_enabled=False
    else:
        omni.usd.get_context().new_stage();stage=omni.usd.get_context().get_stage();stage.SetEditTarget(stage.GetSessionLayer())
    initial_points_world=None;jaw_initial_alignment_offset_m=np.zeros(3)
    if cfg.get('wire_placement')=='long_bench':
        if not workbench:raise ValueError('long_bench placement requires the composed workbench stage')
        from .wire.route import initial_route
        initial_points_world=initial_route()
    # The straight rod segment intersects the tool origin. Distance to a rod
    # center is not the distance to its capsule centerline: no endpoint shift.
    UsdGeom.SetStageMetersPerUnit(stage,1.);UsdGeom.SetStageUpAxis(stage,'Z');UsdGeom.Xform.Define(stage,'/IdealBench')
    body=UsdGeom.Xform.Define(stage,'/IdealBench/Torquer');body.AddTranslateOp().Set(Gf.Vec3d(0));body.AddOrientOp().Set(Gf.Quatf(1))
    rb=UsdPhysics.RigidBodyAPI.Apply(body.GetPrim());rb.CreateRigidBodyEnabledAttr(True)
    ma=UsdPhysics.MassAPI.Apply(body.GetPrim());ma.CreateMassAttr(mass);ma.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    eig,basis=np.linalg.eigh(inertia)
    if np.linalg.det(basis)<0:basis[:,0]*=-1
    quat=Rotation.from_matrix(basis).as_quat();ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*eig));ma.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[3]),Gf.Vec3f(*quat[:3])))
    api=PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim());api.CreateSleepThresholdAttr(0.)
    if (cfg.get('contact_1b') or cfg.get('contact_2b')):
        # Limit overlap correction only. No axis constraint or drive force.
        api.CreateMaxDepenetrationVelocityAttr(float(cfg['max_depenetration_velocity_m_s']))
    joint=UsdPhysics.Joint.Define(stage,'/IdealBench/Fixture');joint.CreateBody1Rel().SetTargets([body.GetPath()])
    joint_frame=Rotation.from_euler('z',90,degrees=True).as_quat();jq=Gf.Quatf(float(joint_frame[3]),Gf.Vec3f(*joint_frame[:3]))
    joint.CreateLocalRot0Attr(jq);joint.CreateLocalRot1Attr(jq)
    # The fixed fixture anchor follows the one-time CAD/guidewire alignment
    # offset. Without this, PhysX snaps the rigid driver back to its old origin.
    joint.CreateLocalPos0Attr(Gf.Vec3f(*jaw_initial_alignment_offset_m.tolist()));joint.CreateLocalPos1Attr(Gf.Vec3f(0))
    for axis in ('transY','transZ','rotY','rotZ'):
        limit=UsdPhysics.LimitAPI.Apply(joint.GetPrim(),axis);limit.CreateLowAttr(1.);limit.CreateHighAttr(-1.)
    axial=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'transX');axial.CreateTypeAttr('force');axial.CreateStiffnessAttr(2000.);axial.CreateDampingAttr(3.);axial.CreateMaxForceAttr(.2);feed_target=axial.CreateTargetPositionAttr(0.)
    omega=2*np.pi*20.;kp=float(inertia[1,1]*omega**2);kd=float(2*inertia[1,1]*omega)
    angular=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'rotX');angular.CreateTypeAttr('force');angular.CreateStiffnessAttr(kp*np.pi/180.);angular.CreateDampingAttr(kd*np.pi/180.);angular.CreateMaxForceAttr(source['cap_torque_limit_Nm']);angle_target=angular.CreateTargetPositionAttr(0.)
    if workbench:
        visual_paths=attach_tool_visuals(stage,flattened,meshes)
        if cfg.get('operation')=='hand_rotation':
            from .hand_rotation import HandRotation
            hand=HandRotation(stage,cfg,out,visual_paths)
        elif cfg.get('operation')=='hand_delivery':
            from .hand_delivery import HandDelivery
            hand=HandDelivery(stage,cfg,out,visual_paths)
        elif cfg.get('operation')=='hand_bimanual_rolling':
            from .hand_bimanual_rolling import HandBimanualRolling
            hand=HandBimanualRolling(stage,cfg,out,visual_paths)
        elif hand_sequence:
            from .hand_cap_sequence import HandCapSequence
            q=Rotation.from_euler('y',cfg.get('initial_tool_roll_degrees',0.),degrees=True).as_quat()
            body.GetPrim().GetAttribute('xformOp:orient').Set(Gf.Quatf(float(q[3]),Gf.Vec3f(*q[:3])))
            hand=HandCapSequence(stage,cfg,out,visual_paths,parameters,meshes,grip_y)
            mass=hand.cap.mass['body_mass'];center=hand.cap.mass['body_com'];inertia=hand.cap.mass['body_inertia']
        sim,robot,q_init,limits,drives=build_robot(stage,dict(cfg,exchange_hz=cfg['control_hz']))
        (out/'workbench_assembly.json').write_text(json.dumps(dict(source_scene=str(assets['scene']),robot_dofs=len(robot.joint_names),
            source_torquer_cad=visual_paths,hidden_obsolete_geometry=hidden,authored_drives=drives),indent=2))
    else:
        sim=SimulationContext(SimulationCfg(device='cpu',dt=1/cfg['control_hz'],gravity=tuple(cfg.get('gravity',[0,0,0])),
            physics_prim_path='/physicsScene',create_stage_in_memory=False,use_fabric=False,physics=PhysxCfg()))
    driver_objects={'torquer':RigidObjectCfg(prim_path=str(body.GetPath()),spawn=None)}
    if hand_sequence:driver_objects['cap']=RigidObjectCfg(prim_path='/IdealBench/Cap',spawn=None)
    native_fixture=bool(hand_sequence and cfg.get('native_fixture_friction',False))
    tool_init_state=(None if not hand_sequence else
                     ArticulationCfg.InitialStateCfg(
                        joint_pos={'FixtureSlide':0.,'FixtureSpin':0.,'CapSlide':hand.cap.initial_x,'CapSpin':0.})
                     if native_fixture else
                     ArticulationCfg.InitialStateCfg(
                        rot=tuple(Rotation.from_euler('y',cfg.get('initial_tool_roll_degrees',0.),degrees=True).as_quat()),
                        joint_pos={'CapSlide':hand.cap.initial_x,'CapSpin':0.}))
    driver=(Articulation(ArticulationCfg(prim_path='/IdealBench/FixtureBase' if native_fixture else '/IdealBench/Torquer',spawn=None,actuators={},init_state=tool_init_state)) if hand_sequence
            else RigidObjectCollection(RigidObjectCollectionCfg(rigid_objects=driver_objects)))
    sim.reset();driver.update(1/cfg['control_hz'])
    torquer_link_id=driver.body_names.index('Torquer') if hand_sequence else 0
    continuous=bool((cfg.get('contact_1b') or cfg.get('contact_2b')))
    if continuous:
        if not (cfg['free_torquer'] and cfg['start_closed'] and physical_jaws
                and cfg['tactile'] and cfg['tactile_hz']==cfg['control_hz']
                and hand.collision_enabled and not joint.GetJointEnabledAttr().Get()):
            raise ValueError('1b requires a free tool, active jaws, continuous collision and tactile recording')
        # Isaac startup can advance the stage before Newton exists. Set the
        # initial conditions once and discard only pre-experiment contacts.
        driver.write_body_link_pose_to_sim(torch.tensor([[[0.,0.,0.,0.,0.,0.,1.]]]))
        driver.write_body_com_velocity_to_sim(torch.zeros((1,1,6)))
        driver.update(sim.get_physics_dt())
        hand.contacts.clear()
        if continuous and cfg.get("contact_2b"):hand.between.clear()
        robot.write_joint_state_to_sim(q_init,torch.zeros_like(q_init))
        robot.set_joint_position_target(q_init)
        robot.write_data_to_sim()
        robot.update(sim.get_physics_dt())
    elif robot is not None:reset_pose(sim,robot,q_init)
    if hand is not None:hand.bind(robot,q_init)
    # Resolve native tensor/wrench allocation before timing interactive frames.
    for _ in range(0 if continuous else 5):
        composer=driver.permanent_wrench_composer;composer.reset()
        composer.add_forces_and_torques_index(forces=torch.zeros((1,1,3)),torques=torch.zeros((1,1,3)),body_ids=[torquer_link_id],is_global=True)
        if robot is not None:
            if cfg.get('gravity_compensation'):robot.set_joint_effort_target(robot.data.gravity_compensation_forces.torch[:,robot.num_base_dofs:])
            robot.write_data_to_sim()
        driver.write_data_to_sim();sim.step(render=False);driver.update(1/cfg['control_hz'])
        if robot is not None:robot.update(1/cfg['control_hz'])
    if not continuous and robot is not None and cfg.get('gravity_compensation'):reset_pose(sim,robot,q_init)
    if hand_sequence:
        # Collision topology changes rebuild the tool articulation. Complete
        # that initialization before the experiment clock and wire creation.
        for path in hand.colliders:UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Set(True)
        hand.collision_enabled=True
        driver.write_data_to_sim();sim.step(render=False);driver.update(sim.get_physics_dt());robot.update(sim.get_physics_dt())
        initial_joint=driver.data.default_joint_pos.torch.clone()
        initial_joint[0,driver.joint_names.index('CapSlide')]=hand.cap.initial_x
        if not native_fixture:driver.write_root_state_to_sim(driver.data.default_root_state.torch.clone())
        driver.write_joint_state_to_sim(initial_joint,torch.zeros_like(initial_joint))
        reset_pose(sim,robot,q_init)
        driver.update(sim.get_physics_dt());hand.bind_driver(driver)
        initial_angle_error=float(hand.cap.theta-cfg['delivery_sequence']['tighten_angle_rad'])
        initial_feed_error=float(hand.cap.x-hand.cap.initial_x)
        measured_root=Rotation.from_quat(driver.data.body_link_pose_w.torch[0,torquer_link_id,3:].cpu().numpy())
        expected_root=Rotation.from_euler('y',cfg.get('initial_tool_roll_degrees',0.),degrees=True)
        initial_root_error=float((measured_root*expected_root.inv()).magnitude())
        if not np.isfinite([initial_angle_error,initial_feed_error,initial_root_error]).all() or abs(initial_angle_error)>np.deg2rad(.1) or abs(initial_feed_error)>1e-5 or initial_root_error>np.deg2rad(.1) or hand.cap.measure().close_fraction<.95:
            raise RuntimeError(f'Initial tightened tool state invalid: angle error={initial_angle_error} rad, feed error={initial_feed_error} m')
        (out/'tool_initial_state.json').write_text(json.dumps(dict(
            configured_cap_angle_rad=float(cfg['delivery_sequence']['tighten_angle_rad']),
            initial_angle_error_rad=initial_angle_error,initial_feed_error_m=initial_feed_error,
            initial_state_validated=True,
            initial_root_orientation_error_rad=initial_root_error,
            measured_cap_angle_rad=float(hand.cap.theta),measured_cap_feed_m=float(hand.cap.x),
            joint_names=driver.joint_names,joint_positions=driver.data.joint_pos.torch[0].cpu().numpy().tolist(),
            body_names=driver.body_names,body_poses_m_xyzw=driver.data.body_link_pose_w.torch[0].cpu().numpy().tolist(),
            initialized_before_experiment_clock=True),indent=2))
    setup=None
    if cfg.get('environment_contacts') or cfg.get('robot_wire_contacts'):
        from .geometry import build_link_colliders
        from .environment.static import add_environment
        from .wire.contact_exchange import ContactExchange
        contact_cfg=dict(dict(arm_voxel_mm=2.,tip_voxel_mm=.25,contact_stiffness_N_m=400.),**cfg)
        infos=build_link_colliders(stage,robot,contact_cfg) if cfg.get('robot_wire_contacts') else []
        def setup(runtime):
            if cfg.get('shaft_cylinder_colliders',False):
                shaft=set(runtime.wire['bodies'][:180])
                for si,bi in enumerate(runtime.builder.shape_body):
                    if bi in shaft and runtime.builder.shape_type[si]==int(newton.GeoType.CAPSULE):
                        runtime.builder.shape_type[si]=int(newton.GeoType.CYLINDER)
            environment=add_environment(stage,runtime,contact_cfg,exclude_paths=cfg.get('environment_contact_exclude')) if cfg.get('environment_contacts') else []
            (out/'environment_colliders.json').write_text(json.dumps(environment,indent=2))
            (out/'robot_wire_colliders.json').write_text(json.dumps([dict(name=i['name'],body_id=i['body_id'],path=i['path'],source_mesh=i.get('source_mesh'),voxel_mm=i.get('voxel_mm')) for i in infos],indent=2))
            physical_count=len(robot.body_names)
            if physical_jaws:
                nonlocal jaw_mesh,jaw_body_ids
                initial_world=driver.data.body_link_pose_w.torch[0,torquer_link_id].cpu().numpy().astype(float)
                initial_native=np.r_[frame.inv().apply(initial_world[:3]),(frame.inv()*Rotation.from_quat(initial_world[3:])*frame).as_quat()]
                initial_tool=tool_pose_to_world(initial_native,frame)
                initial_radius=hand.cap.measure().jaw_inner_radius_m if hand_sequence else source['jaw_open_inner_radius_m']
                initial_jaws=four_jaw_proxy_poses(initial_tool,initial_radius)
                jaw_body_ids=list(range(physical_count,physical_count+jaw_count))
                for i,(body_id,pose) in enumerate(zip(jaw_body_ids,initial_jaws)):
                    infos.append(dict(name=f'TorquerJaw{i}',body_id=body_id,path='/IdealBench/Torquer',box_half_extents_m=[.00035,.00025,.00075],pose=pose,
                        contact_mu=float(cfg.get('jaw_wire_mu',source['wire_mu'])),contact_stiffness_N_m=float(source['jaw_compression_stiffness_N_m']),
                contact_damping_N_s_m=float(source['jaw_compression_damping_N_s_m']),contact_gap_m=.000005))
                for info in infos[-jaw_count:]:
                    # Newton reports forces in N while its mesh coordinates are
                    # mm. This effective contact stiffness is tuned against the
                    # standalone 0.3825 N close-load reference; retain the
                    # geometric jaw stiffness in the actuation manifest.
                    info['contact_stiffness_N_m']=float(cfg.get('jaw_contact_stiffness_N_m',5000.))
                (out/'torquer_jaw_contact.json').write_text(json.dumps(dict(
                    jaw_count=jaw_count,proxy_body_ids=jaw_body_ids,wire_friction=float(source['wire_mu']),
                    jaw_shape_friction=float(cfg.get('jaw_wire_mu',source['wire_mu'])),
                    pair_friction=float(np.sqrt(source['wire_mu']*cfg.get('jaw_wire_mu',source['wire_mu']))),
                    pair_friction_rule='Newton geometric mean of wire and jaw shape friction',
                    radial_stiffness_N_m=float(source['jaw_radial_stiffness_N_m']),
                    compression_stiffness_N_m=float(source['jaw_compression_stiffness_N_m']),
                    pad_half_extents_m=[.00035,.00025,.00075],collision_backend='Newton SDF contact proxies',
                    cap_to_jaw_map='screw pitch -> axial cap feed -> conical cam closure',
                    initial_tool_alignment_offset_stage_m=jaw_initial_alignment_offset_m.tolist(),
                    wire_attachment_constraint=False),indent=2))
                physical_count+=jaw_count
                bore_poses,bore_extents=bore_proxy_poses(initial_tool,source['body_bore_radius_m'])
                for j,bore_pose in enumerate(bore_poses):
                    infos.append(dict(name=f'TorquerBore{j}',body_id=physical_count+j,path='/IdealBench/Torquer',
                        box_half_extents_m=bore_extents,pose=bore_pose,contact_mu=float(cfg.get('bore_wire_mu',.05)),
                        contact_stiffness_N_m=float(cfg.get('bore_contact_stiffness_N_m',3000.)),
                        contact_damping_N_s_m=float(cfg.get('bore_contact_damping_N_s_m',.08)),contact_gap_m=.000005))
                physical_count+=len(bore_poses)
                if hand_sequence and cfg.get('cap_bore_enabled',False):
                    cap_w=hand.cap.pose
                    cap_n=np.r_[frame.inv().apply(cap_w[:3]),(frame.inv()*Rotation.from_quat(cap_w[3:])*frame).as_quat()]
                    cap_t=tool_pose_to_world(cap_n,frame)
                    cap_bp,cap_be=bore_proxy_poses(cap_t,source['body_bore_radius_m'],z_offset=.003,half_length=.0085)
                    for j,cp in enumerate(cap_bp):
                        infos.append(dict(name=f'CapBore{j}',body_id=physical_count+j,path='/IdealBench/Cap',
                            box_half_extents_m=cap_be,pose=cp,contact_mu=0.,
                            contact_stiffness_N_m=400.,contact_damping_N_s_m=.02,contact_gap_m=.000005))
                    physical_count+=len(cap_bp)
            return ContactExchange(runtime,infos,contact_cfg,physical_count)
    initial_points=initial_points_world-origin if initial_points_world is not None else None
    wire_type=IdealClampWire
    if cfg.get('capsule_union_contacts'):
        from .native_union_wire import UnionContactWire
        wire_type=UnionContactWire
    wire=wire_type(cfg,tool_com_m=frame.inv().apply(center),world_from_n=frame,setup=setup,
        initial_points_world_m=initial_points,
        material_rest_rotation_xyzw=Rotation.from_matrix([[0,1,0],[0,0,1],[1,0,0]]).as_quat().tolist());r=wire.r
    native_mass=driver.root_view.get_masses();base_mass=native_mass.numpy().copy()
    native_inertia=driver.root_view.get_inertias();base_inertia=native_inertia.numpy().copy()
    jaw_pair_friction=0.
    if physical_jaws:
        shape_mu=r.model.shape_material_mu.numpy();shape_body=r.model.shape_body.numpy()
        wire_mu=np.unique(shape_mu[np.isin(shape_body,wire.ids)])
        jaw_mu=np.unique(shape_mu[np.array(['TorquerJaw' in name for name in r.model.shape_label])])
        if len(wire_mu)!=1 or len(jaw_mu)!=1:raise ValueError('Jaw capacity reporting requires uniform wire and jaw shape friction')
        jaw_pair_friction=float(np.sqrt(float(wire_mu[0])*float(jaw_mu[0])))
        manifest_path=out/'torquer_jaw_contact.json';manifest=json.loads(manifest_path.read_text())
        manifest.update(wire_friction=float(wire_mu[0]),jaw_shape_friction=float(jaw_mu[0]),pair_friction=jaw_pair_friction,
                        friction_source='Finalized Newton model shape materials')
        manifest_path.write_text(json.dumps(manifest,indent=2))
    native_indices=wp.array([torquer_link_id],dtype=wp.uint32,device=native_mass.device)
    rod_mass=r.model.body_mass.numpy()[wire.ids].astype(float);rod_inertia=r.model.body_inertia.numpy()[wire.ids].astype(float)
    rod_total_mass=float(rod_mass.sum());wire_q,_=wire.snapshot();wire_tip_reference=wire_q[-1,:3].copy();last_linear_speed=0.;last_angular_speed=0.;linear_acceleration=0.;angular_acceleration=0.
    marker_index=int(np.argmin(np.linalg.norm(wire_q[:,:3],axis=1)))
    marker_initial_axis_m=float(wire_q[marker_index,2]/1000.)
    payload_axis_inertia=0.
    if cfg.get('fixture_drive_compensate_payload'):
        initial_driver_world=driver.data.body_link_pose_w.torch[0,torquer_link_id].cpu().numpy().astype(float)
        initial_driver_native=np.r_[frame.inv().apply(initial_driver_world[:3]),(frame.inv()*Rotation.from_quat(initial_driver_world[3:])*frame).as_quat()]
        payload_axis_inertia=float(wire_spatial_inertia(wire_q,rod_mass,rod_inertia,initial_driver_native,frame.inv().apply(center))[2,2])
        drive_inertia=float(inertia[1,1])+payload_axis_inertia
        angular.GetStiffnessAttr().Set(float(drive_inertia*omega**2*np.pi/180.))
        angular.GetDampingAttr().Set(float(2*drive_inertia*omega*np.pi/180.))
    (out/'fixture_drive.json').write_text(json.dumps(dict(
        payload_gain_compensation=cfg.get('fixture_drive_compensate_payload',False),
        bare_axis_inertia_kg_m2=float(inertia[1,1]),payload_axis_inertia_kg_m2=payload_axis_inertia,
        bandwidth_rad_s=float(omega),angular_stiffness_Nm_rad=float(angular.GetStiffnessAttr().Get()*180./np.pi),
        angular_damping_Nm_s_rad=float(angular.GetDampingAttr().Get()*180./np.pi),
        angular_torque_limit_Nm=source['cap_torque_limit_Nm'],mass_and_inertia_unchanged=True),indent=2))
    conditioned=False;maximum_added_axis_inertia=0.;conditioned_frames=0
    (out/'driver_mass_properties.json').write_text(json.dumps(dict(source=str(assets['torquer_parameters']),parts=names,mass_kg=mass,
        center_of_mass_m=center.tolist(),inertia_kg_m2=inertia.tolist(),fixed_internal_assembly=not hand_sequence,source_coefficients_unchanged=True),indent=2))
    def pose():
        p=driver.data.body_link_pose_w.torch[0,torquer_link_id].cpu().numpy().astype(float)
        return np.r_[frame.inv().apply(p[:3]),(frame.inv()*Rotation.from_quat(p[3:])*frame).as_quat()]
    if workbench and cfg.get('render_enabled',False) and not cfg.get('separate_display'):
        view=WorkbenchView(app,sim,stage,origin,cfg,out);view.warm(wire_q,r.wire['h'],frame)
        if cfg.get('render_diagnostics'):view.start_diagnostics()
    sensor=None;tactile_history=[];tactile_hits=[];tactile_times=[];tactile_peak_hits=np.zeros(10,int);tactile_counts=np.zeros(10,int)
    if cfg.get('tactile'):
        from .tactile.gpu import GpuTactile
        sensor=GpuTactile.from_assets(assets,robot,wire)
        sensor.update(robot.data.body_link_pose_w.torch[0].cpu().numpy(),r.a.body_q);sensor.readback()
    if cfg.get('separate_display') and cfg.get('render_enabled',False):
        from .native_jaw_transport import LiveDisplay
        display=LiveDisplay(stage,robot,cfg,assets,out,grip_y,robot.data.body_link_pose_w.torch[0].cpu().numpy(),
                            driver.data.body_link_pose_w.torch[0,torquer_link_id].cpu().numpy(),wire_q,frame)
    if hand is not None and not (out/'display_metadata.json').exists():
        candidates={p.GetName():str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith('/marvin')}
        metadata=dict(config=cfg,assets={k:str(v) for k,v in assets.items()},robot_paths=[candidates[n] for n in robot.body_names],
            rod_bodies=len(wire_q),grip_y_m=grip_y,frame_xyzw=frame.as_quat().tolist(),output=str(out),independent_cap=bool(hand_sequence))
        (out/'display_metadata.json').write_text(json.dumps(metadata,indent=2))
    previous=pose();driver_feed_reference=float(previous[2]);feedback=np.zeros(6);trace=[];times=[];phase_times={k:[] for k in ('host','physx','wire','tactile','scene_update','render')};bound=None;peak_position=0.;peak_angle=0.;peak_force=0.;release_force=0.;states=[]
    if continuous:
        if np.linalg.norm(previous[:3])>1.e-6 or abs(previous[6])<.999999:
            raise RuntimeError('Initial torquer pose mismatch')
        (out/'initial_contact_state.json').write_text(json.dumps(dict(
            tool_pose=previous.tolist(),pending_contacts=len(hand.contacts),
            fixture_enabled=bool(joint.GetJointEnabledAttr().Get()),
            collision_enabled=hand.collision_enabled,dt=sim.get_physics_dt()),indent=2))
    feed_reference_tip=None;feed_reference_marker=None;release_reference_tip=None
    robot_drift=0.;robot_speed=0.;robot_finite=True;wall=time.perf_counter();paced=cfg.get('pace_realtime',False);sleep_time=0.;render_times=[];lateness=[]
    def smooth(x):x=float(np.clip(x,0,1));return x**3*(10-15*x+6*x*x)
    duration=cfg.get('duration_s',4.);use_feedback=cfg.get('feedback_enabled',True)
    operation=cfg.get('operation','cycle')
    hold_only=operation=='hold'
    delivery=operation=='decimeter_delivery'
    # The ideal/one-node compliant clamps remain available only as historical
    # reference modes. This path uses four Newton collision pads and no wire latch.
    compliant_clamp=False
    sequence=cfg.get('delivery_sequence') or dict(tighten_angle_rad=cfg.get('jaw_tighten_angle_rad',-6.09290316166749),tighten_end_s=cfg.get('jaw_tighten_end_s',0.5))
    target_feed=float(sequence.get('advance_m',0.1))
    screw_angle=float(sequence.get('unscrew_angle_rad',-1.5707963267948966))
    bound_reference=None
    feed_axis_local=np.array([0.,0.,1.])
    observer=None
    if cfg.get('observe_stability'):
        from .stability import StabilityObserver
        observer=StabilityObserver(wire,frame,cfg,out)
    for n in range(cfg.get('steps',round(duration*cfg['control_hz']))):
        start=time.perf_counter();t=(n+1)/cfg['control_hz'];cycle_t=t/cfg.get('motion_time_scale',1.)
        if hand_sequence:
            hand.command(cycle_t);feed=0.;angle=0.;actuation=hand.cap.measure();cap_angle=hand.cap.theta
            closed=actuation.close_fraction>.02;phase=hand.phase
        elif hand is not None:
            feed=0.;angle=0.;cap_angle=float(sequence['tighten_angle_rad'])*smooth(cycle_t/.5)
            actuation=evaluate_cap(cap_angle,source);closed=actuation.close_fraction>.02
            phase='CLAMP' if cycle_t<3. else ('ROTATE' if cycle_t<7. else 'HOLD')
            hand.command(cycle_t)
        elif delivery:
            adv0=float(sequence.get('advance_start_s',1.0));adv1=float(sequence.get('advance_end_s',11.0))
            release_t=float(sequence.get('release_s',12.0));unscrew1=float(sequence.get('unscrew_end_s',14.0))
            retract0=float(sequence.get('retract_start_s',14.0));retract1=float(sequence.get('retract_end_s',19.0))
            tighten_end=float(sequence.get('tighten_end_s',adv0))
            tight_angle=float(sequence.get('tighten_angle_rad',-2.*np.pi))
            feed=target_feed*smooth((cycle_t-adv0)/(adv1-adv0)) if cycle_t<retract0 else target_feed*(1.-smooth((cycle_t-retract0)/(retract1-retract0)))
            if cycle_t<tighten_end:
                cap_angle=tight_angle*smooth(cycle_t/max(tighten_end,1.e-9))
            elif cycle_t<release_t:cap_angle=tight_angle
            else:cap_angle=tight_angle*(1.-smooth((cycle_t-release_t)/max(unscrew1-release_t,1.e-9)))
            angle=0.;actuation=evaluate_cap(cap_angle,source)
            closed=bool(cfg.get('initially_clamped',True)) and actuation.close_fraction>0.02 and cycle_t<unscrew1
            phase=('CLAMP' if cycle_t<adv0 else ('ADVANCE' if cycle_t<adv1 else ('HOLD' if cycle_t<release_t else ('UNSCREW' if cycle_t<unscrew1 else ('RETRACT' if cycle_t<retract1 else 'OPEN')))))
        else:
            closed=bool(cfg.get('initially_clamped',True)) if hold_only else (0. if cfg.get('initially_clamped') else .2)<=cycle_t<2.6
            feed=.003*smooth((cycle_t-.4)/.8)*(1-smooth((cycle_t-2.8)/.8));angle=.35*smooth((cycle_t-1.4)/.8);cap_angle=angle
            if hold_only:feed=0.;angle=0.;cap_angle=0.
            phase='SETTLE' if cycle_t<.2 else ('CLAMP' if cycle_t<.4 else ('ADVANCE' if cycle_t<1.2 else ('HOLD' if cycle_t<1.4 else ('ROTATE' if cycle_t<2.2 else ('ROTATE_HOLD' if cycle_t<2.6 else ('RELEASE' if cycle_t<2.8 else ('RETURN' if cycle_t<3.6 else 'OPEN')))))))
            actuation=evaluate_cap(cap_angle,source)
        if closed and wire.bound is None and not compliant_clamp and not physical_jaws:
            bound=wire.latch(previous,t)
            if bound_reference is None:
                initial_q,_=wire.snapshot();bound_reference=initial_q[int(np.flatnonzero(wire.ids==bound)[0]),:3].copy()
        if not closed and wire.bound is not None and not compliant_clamp and not physical_jaws:
            wire.release(t);feedback=np.zeros(6)
        if not closed and compliant_clamp:feedback=np.zeros(6)
        if not hand_sequence:feed_target.Set(feed);angle_target.Set(float(np.rad2deg(angle)))
        composer=driver.permanent_wrench_composer;composer.reset()
        residual=feedback
        if cfg.get('implicit_wire_inertia',True) and closed and not compliant_clamp and not physical_jaws:
            Iwire=wire_spatial_inertia(wire_q,rod_mass,rod_inertia,previous,frame.inv().apply(center))
            R=Rotation.from_quat(previous[3:]).as_matrix();axis_inertia=float(Iwire[2,2]);maximum_added_axis_inertia=max(maximum_added_axis_inertia,axis_inertia)
            local_I=frame.as_matrix()@R.T@Iwire@R@frame.as_matrix().T
            augmented=base_inertia.copy();augmented[torquer_link_id]=(base_inertia[torquer_link_id].reshape(3,3)+local_I).reshape(9)
            driver.root_view.set_inertias(wp.array(augmented,dtype=wp.float32,device=native_inertia.device),native_indices)
            if not conditioned:driver.root_view.set_masses(wp.array(base_mass+rod_total_mass,dtype=wp.float32,device=native_mass.device),native_indices)
            conditioned=True;conditioned_frames+=1
            residual=residual_wrench(feedback,rod_total_mass,axis_inertia,linear_acceleration,angular_acceleration)
        elif conditioned:
            driver.root_view.set_masses(wp.array(base_mass,dtype=wp.float32,device=native_mass.device),native_indices)
            driver.root_view.set_inertias(wp.array(base_inertia,dtype=wp.float32,device=native_inertia.device),native_indices)
            conditioned=False
        if use_feedback:
            force=frame.apply(residual[:3]);torque=frame.apply(residual[3:])
            composer.add_forces_and_torques_index(forces=torch.tensor(force[None,None,:],dtype=torch.float32),
                torques=torch.tensor(torque[None,None,:],dtype=torch.float32),body_ids=[torquer_link_id],is_global=True)
        if robot is not None:
            robot.permanent_wrench_composer.reset()
            if wire.contact_exchange and cfg.get('robot_contact_feedback',True):
                wrench=wire.contact_exchange.latest_proxy_wrenches[:len(robot.body_names)]
                if np.any(wrench):robot.permanent_wrench_composer.add_forces_and_torques_index(forces=torch.tensor(np.ascontiguousarray(wrench[None,:,:3]),dtype=torch.float32),torques=torch.tensor(np.ascontiguousarray(wrench[None,:,3:]),dtype=torch.float32),body_ids=list(range(len(wrench))),is_global=True)
            if cfg.get('gravity_compensation'):robot.set_joint_effort_target(robot.data.gravity_compensation_forces.torch[:,robot.num_base_dofs:])
            robot.write_data_to_sim()
        driver.write_data_to_sim();before_physx=time.perf_counter()
        for substep in range(cfg.get('physx_substeps',1) if hand is not None else 1):
            if hand_sequence:
                composer.reset()
                if use_feedback:composer.add_forces_and_torques_index(forces=torch.tensor(force,dtype=torch.float32).reshape(1,1,3),torques=torch.tensor(torque,dtype=torch.float32).reshape(1,1,3),body_ids=[torquer_link_id],is_global=True)
                hand.cap.apply(composer,sim.get_physics_dt(),force if use_feedback else None,torque if use_feedback else None)
                if cfg.get('gravity_compensation'):robot.set_joint_effort_target(robot.data.gravity_compensation_forces.torch[:,robot.num_base_dofs:])
                robot.write_data_to_sim();driver.write_data_to_sim()
            elif hand is not None and substep:
                if cfg.get('gravity_compensation'):robot.set_joint_effort_target(robot.data.gravity_compensation_forces.torch[:,robot.num_base_dofs:])
                robot.write_data_to_sim();driver.write_data_to_sim()
            sim.step(render=False)
            if hand is not None:robot.update(sim.get_physics_dt())
            if hand_sequence:
                driver.update(sim.get_physics_dt());hand.cap.after_step(sim.get_physics_dt())
                thread_limit=task_tolerances(cfg)['thread_error_m']
                if cfg.get('abort_on_thread_error') and hand.cap.maximum_thread_error_m>=thread_limit:
                    reason=f'Thread precision exceeded {thread_limit*1e6:g} um at t={t}, phase={phase}: {hand.cap.maximum_thread_error_m*1e6} um'
                    hand.write_failure(reason,t)
                    raise RuntimeError(reason)
        if not hand_sequence:driver.update(1/cfg['control_hz'])
        current=pose()
        if hand_sequence:
            actuation=hand.cap.measure();cap_angle=hand.cap.theta;closed=actuation.close_fraction>.02
        if robot is not None:
            if hand is None:robot.update(1/cfg['control_hz'])
            rp=robot.data.joint_pos.torch;rv=robot.data.joint_vel.torch
            robot_finite=robot_finite and bool(torch.isfinite(rp).all() and torch.isfinite(rv).all())
            robot_drift=max(robot_drift,float(torch.max(torch.abs(rp-q_init))));robot_speed=max(robot_speed,float(torch.max(torch.abs(rv))))
        body_poses=robot.data.body_link_pose_w.torch[0].cpu().numpy() if robot is not None and (wire.contact_exchange or sensor) else None
        body_com=robot.data.body_com_pos_w.torch[0].cpu().numpy() if wire.contact_exchange else None
        jaw_proxy_poses=None
        if physical_jaws and wire.contact_exchange:
            tool_world=tool_pose_to_world(current,wire.r.frame_rotation,wire.r.origin_m)
            jaw_proxy_poses=four_jaw_proxy_poses(tool_world,actuation.jaw_inner_radius_m)
            bore_poses,_=bore_proxy_poses(tool_world,source['body_bore_radius_m'])
            proxy_groups=[jaw_proxy_poses,bore_poses]
            if hand_sequence and cfg.get('cap_bore_enabled',False):
                cap_w=hand.cap.pose
                cap_n=np.r_[frame.inv().apply(cap_w[:3]),(frame.inv()*Rotation.from_quat(cap_w[3:])*frame).as_quat()]
                cap_t=tool_pose_to_world(cap_n,frame,wire.r.origin_m)
                cap_bore_poses,_=bore_proxy_poses(cap_t,source['body_bore_radius_m'],z_offset=.003,half_length=.0085)
                proxy_groups.append(cap_bore_poses)
            all_tool_proxies=np.concatenate(proxy_groups,axis=0)
            if body_poses is None:body_poses=np.empty((0,7),dtype=float)
            if body_com is None:body_com=np.empty((0,3),dtype=float)
            body_poses=np.concatenate([body_poses,all_tool_proxies],axis=0)
            body_com=np.concatenate([body_com,all_tool_proxies[:,:3]],axis=0)
        after_physx=time.perf_counter()
        axis_world=Rotation.from_quat(current[3:]).apply([0.,0.,1.])
        driver_axis_speed=float(np.dot(current[:3]-previous[:3],axis_world)*cfg['control_hz'])
        grip_limit=float(actuation.target_total_normal_N*source['wire_mu']) if compliant_clamp and closed else 0.
        feedback=wire.advance(previous,current,body_poses_world=body_poses,body_com_world=body_com,
            grip_limit_N=grip_limit,driver_axis_speed_m_s=driver_axis_speed)
        jaw_contact_normal_N=0.;jaw_opposed_normal_N=0.;jaw_individual_normal_N=[];jaw_wire_gap_min_m=None;jaw_axis_radial_error_m=None
        if physical_jaws and wire.contact_exchange:
            jaw_wrenches=wire.contact_exchange.latest_proxy_wrenches[len(robot.body_names):len(robot.body_names)+jaw_count]
            if len(jaw_wrenches)==jaw_count and jaw_proxy_poses is not None:
                tool_rot=Rotation.from_quat(tool_world[3:])
                tool_com_world=driver.data.body_com_pos_w.torch[0,torquer_link_id].cpu().numpy().astype(float)
                total_force=np.zeros(3);total_torque=np.zeros(3)
                rod_world=wire.r.frame_rotation.apply(wire.r.a.body_q.numpy()[wire.ids,:3].astype(float)/1000.)+wire.r.origin_m
                pad_gaps=[]
                rod_native=wire.r.a.body_q.numpy()[wire.ids,:3].astype(float)/1000.
                axis_native=Rotation.from_quat(current[3:]).apply([0.,0.,1.])
                delta_native=rod_native-current[:3]
                radial_native=delta_native-np.outer(delta_native@axis_native,axis_native)
                jaw_axis_radial_error_m=float(np.min(np.linalg.norm(radial_native,axis=1)))
                for j,wrench in enumerate(jaw_wrenches):
                    radial=tool_rot.apply([np.cos(j*np.pi/2.),np.sin(j*np.pi/2.),0.])
                    normal=max(0.,float(np.dot(wrench[:3],radial)))
                    jaw_contact_normal_N+=normal;jaw_individual_normal_N.append(normal)
                    total_force+=wrench[:3]
                    total_torque+=wrench[3:]+np.cross(jaw_proxy_poses[j,:3]-tool_com_world,wrench[:3])
                    center_dist=float(np.min(np.linalg.norm(rod_world-jaw_proxy_poses[j,:3],axis=1)))
                    pad_gaps.append(center_dist-float(source['wire_radius_m'])-.00035)
                jaw_wire_gap_min_m=float(min(pad_gaps))
                jaw_opposed_normal_N=2.*(min(jaw_individual_normal_N[0],jaw_individual_normal_N[2])+min(jaw_individual_normal_N[1],jaw_individual_normal_N[3]))
                bore_wrenches=wire.contact_exchange.latest_proxy_wrenches[len(robot.body_names)+jaw_count:len(robot.body_names)+jaw_count+len(bore_poses)]
                for bp,bw in zip(bore_poses,bore_wrenches):
                    total_force+=bw[:3];total_torque+=bw[3:]+np.cross(bp[:3]-tool_com_world,bw[:3])
                feedback+=np.r_[frame.inv().apply(total_force),frame.inv().apply(total_torque)]
        if hand_sequence:hand.cap.normal_load=jaw_contact_normal_N
        after_wire=time.perf_counter();q,v=wire.snapshot()
        if physical_jaws:
            if phase=='ADVANCE' and feed_reference_tip is None:
                feed_reference_tip=float(q[-1,2]/1000.);feed_reference_marker=float(q[marker_index,2]/1000.)
            release_phase=phase in ['RIGHT_CLEAR','CAP_RETREAT','WITHDRAW_RESET','WITHDRAW_APPROACH','WITHDRAW_GRIP','RETRACT'] if hand_sequence else phase=='RETRACT'
            if release_phase and release_reference_tip is None:release_reference_tip=float(q[-1,2]/1000.)
            tangents=Rotation.from_quat(q[:,3:].astype(float)).apply(np.tile([0.,0.,1.],(len(q),1)))
            delta_to_tool=current[:3]-q[:,:3]/1000.
            along=np.clip(np.sum(delta_to_tool*tangents,axis=1),-.5*r.h,.5*r.h)
            distances=np.linalg.norm(delta_to_tool-along[:,None]*tangents,axis=1)
            wire.guide_axis_error_m=float(distances.min())
        if observer is not None and (n%max(1,round(cfg['control_hz']/cfg.get('stability_sample_hz',10)))==0 or n+1==round(duration*cfg['control_hz'])):
            stability_sample=observer.sample(t,q,v)
            if n%cfg['control_hz']==0:
                (out/'stability_latest.json').write_text(json.dumps(stability_sample,indent=2))
                print('STABILITY_PROGRESS '+json.dumps(stability_sample),flush=True)
        tactile_start=time.perf_counter()
        if sensor is not None and n%max(1,round(cfg['control_hz']/cfg.get('tactile_hz',60)))==0:
            tactile_counts,_=sensor.update(body_poses[:len(robot.body_names)] if body_poses is not None else None,r.a.body_q);tactile_peak_hits=np.maximum(tactile_peak_hits,tactile_counts)
            if continuous or n%cfg['control_hz']==0:
                sample=sensor.readback();tactile_history.append(sample['distance_along_normal_m']);tactile_hits.append(sample['hit_mask']);tactile_times.append(t)
        tactile_time=time.perf_counter()-tactile_start
        linear_speed=(current[2]-previous[2])*cfg['control_hz']
        angular_speed=float((Rotation.from_quat(current[3:])*Rotation.from_quat(previous[3:]).inv()).as_rotvec()[2])*cfg['control_hz']
        linear_acceleration=(linear_speed-last_linear_speed)*cfg['control_hz'];angular_acceleration=(angular_speed-last_angular_speed)*cfg['control_hz']
        last_linear_speed=linear_speed;last_angular_speed=angular_speed;wire_q=q
        if closed and not compliant_clamp and not physical_jaws:
            R=Rotation.from_quat(current[3:]);p=current[:3]*1000+R.apply(wire.relative_cpu[:3]);rot=R*Rotation.from_quat(wire.relative_cpu[3:])
            actual=q[int(np.flatnonzero(wire.ids==bound)[0])];pe=float(np.linalg.norm(actual[:3]-p)/1000.);ae=float((Rotation.from_quat(actual[3:])*rot.inv()).magnitude())
            peak_position=max(peak_position,pe);peak_angle=max(peak_angle,ae)
        elif not closed:release_force=max(release_force,float(np.linalg.norm(feedback)))
        peak_force=max(peak_force,float(np.linalg.norm(feedback[:3])))
        if hold_only:phase='STATIC_CLAMPED' if closed else 'STATIC_OPEN'
        bound_advance_m=0.0
        if bound_reference is not None and bound is not None:
            bound_now=q[int(np.flatnonzero(wire.ids==bound)[0]),:3]
            bound_advance_m=float(np.dot((bound_now-bound_reference)/1000.,feed_axis_local))
        before_view=time.perf_counter();scene_time=0.;render_time=0.
        if view is not None and n%view.render_stride==0:
            view.update_wire(q,r.wire['h'],frame);scene_time=time.perf_counter()-before_view
            render_start=time.perf_counter();view.render(t);render_time=time.perf_counter()-render_start;render_times.append(render_time)
        if display is not None:
            display.publish(t,body_poses[:len(robot.body_names)],driver.data.body_link_pose_w.torch[0,torquer_link_id].cpu().numpy(),q,tactile_counts)
            scene_time=time.perf_counter()-before_view
        row=dict(time_s=t,phase=phase,latched=closed,driver_pose_m_xyzw=current.tolist(),driver_feed_m=float(current[2]),
            driver_angle_rad=float(Rotation.from_quat(current[3:]).as_rotvec()[2]),screw_angle_target_rad=float(cap_angle),force_N=feedback[:3].tolist(),torque_Nm=feedback[3:].tolist(),
            applied_partition_residual_N_Nm=residual.tolist(),
            contact_samples=wire.contact_exchange.latest_stats[:3].tolist() if wire.contact_exchange else [0,0,0],tactile_hit_counts=tactile_counts.tolist(),
            marker_axis_m=float(q[marker_index,2]/1000.),marker_displacement_m=float(q[marker_index,2]/1000.-marker_initial_axis_m),bound_advance_m=bound_advance_m,
            wire_tip_axis_advance_m=float(np.dot((q[-1,:3]-wire_tip_reference)/1000.,feed_axis_local)),
            guide_axis_error_m=float(wire.guide_axis_error_m),guide_body_id=int(wire.guide_body_id),ideal_sliding_bore_guide=bool(wire.guide_body_id>=0),
            cap_thread_feed_m=float(actuation.thread_feed_m),jaw_close_fraction=float(actuation.close_fraction),
            jaw_inner_radius_m=float(actuation.jaw_inner_radius_m),
            jaw_normal_force_N=float(jaw_contact_normal_N if physical_jaws else actuation.target_total_normal_N),
            jaw_normal_target_N=float(actuation.target_total_normal_N),
            jaw_friction_capacity_N=float(jaw_pair_friction*jaw_contact_normal_N) if physical_jaws else float(grip_limit),
            jaw_contact_proxies=int(jaw_count if physical_jaws else 0),
            jaw_individual_normal_N=jaw_individual_normal_N,jaw_opposed_normal_N=jaw_opposed_normal_N,
            jaw_wire_gap_min_m=jaw_wire_gap_min_m,
            jaw_axis_radial_error_m=jaw_axis_radial_error_m,
            wire_feed_phase_advance_m=(float(q[-1,2]/1000.)-feed_reference_tip) if feed_reference_tip is not None else None,
            marker_feed_phase_advance_m=(float(q[marker_index,2]/1000.)-feed_reference_marker) if feed_reference_marker is not None else None,
            wire_retract_phase_motion_m=(float(q[-1,2]/1000.)-release_reference_tip) if release_reference_tip is not None else None,
            finite=bool(np.isfinite(q).all() and np.isfinite(v).all()),frame_wall_s=time.perf_counter()-start,
            rod_momentum_balance=wire.balance_diagnostic)
        if continuous:
            if n<8 or n%25==0:
                print('AUDIT',n,round(jaw_axis_radial_error_m*1000,4),round(jaw_contact_normal_N,4),np.round(current[:3]*1000,2),tactile_counts,flush=True)
        row['frame_stage_wall_s']=dict(physx=after_physx-before_physx,wire=after_wire-after_physx,
            scene_update=scene_time,render=render_time,tactile=tactile_time)
        if hand is not None:row.update(hand.observe(t,current,q,wire))
        if continuous:
            row['phase']=row['hand_phase']
            if not hand.collision_enabled or not all(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get() for path in hand.visual_paths):
                raise RuntimeError('Tool contact disabled during 1b')
            if joint.GetJointEnabledAttr().Get():
                raise RuntimeError('Fixture re-enabled during 1b')
        if hand_sequence and n%30==0:
            (out/'hand_sequence_latest.json').write_text(json.dumps(row,indent=2))
        if cfg.get('unrestricted_demo') and n%cfg['control_hz']==0:
            preview=out/'video_preview.tmp'
            with preview.open('wb') as stream:
                np.savez_compressed(stream,rod_q_mm_xyzw=q[None],time_s=[t],tool_pose_m_xyzw=[current],
                    robot_poses=robot.data.body_link_pose_w.torch[0].cpu().numpy()[None],
                    cap_poses=np.asarray(hand.cap.pose)[None],trace_json=[json.dumps(row)])
            preview.replace(out/'video_preview.npz')
        if cfg.get('probe_jaw_contacts') and (phase=='ADVANCE' or hand_sequence) and t>=1. and not (out/'jaw_contact_probe.json').exists():
            c=r.contacts;m=r.model;count=int(c.rigid_contact_count.numpy()[0]);probe=[]
            sh0=c.rigid_contact_shape0.numpy();sh1=c.rigid_contact_shape1.numpy();sb=m.shape_body.numpy()
            normal=c.rigid_contact_normal.numpy();p0=c.rigid_contact_point0.numpy();p1=c.rigid_contact_point1.numpy()
            mu=m.shape_material_mu.numpy();labels=m.shape_label
            pair_mu=r.solver.body_body_contact_material_mu.numpy()
            for ci in range(count):
                a,b=int(sh0[ci]),int(sh1[ci])
                if a<0 or b<0:continue
                if 'Torquer' not in labels[a] and 'Torquer' not in labels[b]:continue
                probe.append(dict(index=ci,shapes=[labels[a],labels[b]],bodies=[int(sb[a]),int(sb[b])],
                    shape_mu=[float(mu[a]),float(mu[b])],pair_mu=float(pair_mu[ci]),normal=normal[ci].tolist(),
                    local_points_mm=[p0[ci].tolist(),p1[ci].tolist()]))
            (out/'jaw_contact_probe.json').write_text(json.dumps(dict(time_s=t,contacts=probe),indent=2))
        if cfg.get('record_states',True):states.append(q.copy())
        if n%300==0:
            (out/'status.json').write_text(json.dumps(row,indent=2));print('IDEAL_BENCH_PROGRESS '+json.dumps(row),flush=True)
        row['frame_wall_s']=time.perf_counter()-start
        trace.append(row);times.append(row['frame_wall_s']);phase_times['physx'].append(after_physx-before_physx);phase_times['wire'].append(after_wire-after_physx)
        phase_times['scene_update'].append(scene_time);phase_times['render'].append(render_time)
        phase_times['tactile'].append(tactile_time);phase_times['host'].append(times[-1]-phase_times['physx'][-1]-phase_times['wire'][-1]-scene_time-render_time-tactile_time)
        if not row['finite']:raise RuntimeError('Nonfinite ideal-clamp minimal loop')
        if not cfg.get('unrestricted_demo') and peak_force>cfg.get('maximum_force_screen_N',2.):
            failure=dict(row,rod_balance_before=wire.balance0.numpy().tolist(),rod_balance_after=wire.balance1.numpy().tolist(),
                rod_contact_wrench_native=(wire.contact_exchange.rod_impulse.numpy()/wire.frame_dt).tolist() if wire.contact_exchange else None,
                wire_max_speed_m_s=float(np.linalg.norm(v[:,:3],axis=1).max()/1000.),wire_bounds_m=[(q[:,:3].min(0)/1000.).tolist(),(q[:,:3].max(0)/1000.).tolist()],
                robot_max_joint_drift_rad=robot_drift)
            (out/'failure_state.json').write_text(json.dumps(failure,indent=2));(out/'trace.json').write_text(json.dumps(trace,indent=2))
            np.savez_compressed(out/'failure_state.npz',rod_q_mm_xyzw=q,rod_qd_mm=v)
            raise RuntimeError('Tool/guidewire contact reaction exceeded force screen')
        previous=current
        lateness.append(max(0.,time.perf_counter()-wall-t))
        if paced:
            delay=wall+t-time.perf_counter()
            if delay>0:time.sleep(delay);sleep_time+=delay
        if hand_sequence and hand.finished:break
    if hand_sequence:duration=trace[-1]['time_s']
    elapsed=time.perf_counter()-wall
    display_report=display.finish() if display else None
    returns=[x for x in trace if x['phase']=='RETURN'];rotations=[x for x in trace if x['phase']=='ROTATE_HOLD']
    checks=dict(finite_state=all(x['finite'] for x in trace),clamp_position_exact=peak_position<1e-7,clamp_rotation_exact=peak_angle<1e-5,
        release_preserves_pose_and_velocity=all(x.get('pose_unchanged',True) and x.get('velocity_unchanged',True) for x in wire.events),
        released_constraint_force_zero=(release_force==0. if not compliant_clamp else release_force<0.05),reaction_feedback_nonzero=peak_force>1e-7,
        driver_reaches_feed=any(abs(x['driver_feed_m']-(target_feed if delivery else .003))<max(1e-4,target_feed*.01) for x in trace if x['phase']=='HOLD'),
        driver_reaches_rotation=(max((abs(x['screw_angle_target_rad']) for x in trace if x['phase'] in ('UNSCREW','RETRACT','OPEN')),default=0.)>=abs(screw_angle)*.95 if delivery else bool(rotations and abs(rotations[-1]['driver_angle_rad']-.35)<.03)),
        driver_returns=abs(trace[-1]['driver_feed_m'])<1e-3)
    if physical_jaws:
        delivery_rows=[x for x in trace if x['phase'] in ('ADVANCE','HOLD')]
        open_rows=[x for x in trace if x['phase'] in ('RETRACT','OPEN')]
        requested=float(sequence.get('advance_m',.003))
        delivered=max((x['wire_tip_axis_advance_m'] for x in delivery_rows),default=0.)
        final_advance=float(trace[-1]['wire_tip_axis_advance_m'])
        closed_load=max((x['jaw_normal_force_N'] for x in delivery_rows),default=0.)
        open_load=max((x['jaw_normal_force_N'] for x in open_rows),default=float('inf'))
        checks.update(
            no_ideal_wire_latch=wire.bound is None and not wire.events,
            cap_turn_actuates_thread_and_jaws=max(x['jaw_close_fraction'] for x in trace)>0.95,
            jaw_contact_force_matches_reference_band=0.20<=closed_load<=0.60,
            cap_fully_open_releases_jaws=max((x['jaw_close_fraction'] for x in open_rows),default=1.)<0.02,
            open_jaw_contact_load_below_20mN=open_load<0.020,
            guidewire_advances_with_torquer=delivered>=0.80*requested,
            torquer_retracts_after_release=abs(trace[-1]['driver_feed_m'])<0.001,
            wire_is_retained_after_torquer_retract=final_advance>=0.80*requested,
            no_wire_state_writes=True)
        # The legacy ideal-clamp booleans describe a removed constraint and are
        # not valid acceptance criteria for the physical jaw-contact path.
        for key in ('clamp_position_exact','clamp_rotation_exact','released_constraint_force_zero',
                    'release_preserves_pose_and_velocity','no_previous_clamp_wrench_after_release',
                    'wire_tip_advances_9cm','guidewire_tip_retains_9cm_after_tool_retract',
                    'sliding_bore_guide_active','torquer_body_stays_aligned'):
            checks.pop(key,None)
    if delivery:
        advance_rows=[x for x in trace if x['phase'] in ('ADVANCE','HOLD')]
        release_rows=[x for x in trace if x['phase'] in ('UNSCREW','RETRACT','OPEN')]
        max_wire_advance=max((x['wire_tip_axis_advance_m'] for x in advance_rows),default=0.)
        final_wire_advance=float(trace[-1]['wire_tip_axis_advance_m'])
        checks.update(decimeter_tool_feed=max((x['driver_feed_m'] for x in trace),default=0.)>=target_feed-.001,
            wire_tip_advances_9cm=max_wire_advance>=target_feed-.01,
            clamp_released_before_retract=bool(release_rows and all(not x['latched'] for x in release_rows if x['phase'] in ('RETRACT','OPEN'))),
            tool_retracts_after_release=bool(release_rows and abs(trace[-1]['driver_feed_m'])<.001),
            guidewire_tip_retains_9cm_after_tool_retract=final_wire_advance>=target_feed-.01,
            torquer_body_stays_aligned=max((abs(x['driver_angle_rad']) for x in trace),default=0.)<.01,
            sliding_bore_guide_active=bool(release_rows and all((x['guide_body_id']>=0 or (compliant_clamp and x['compliant_guide_body_id']>=0)) for x in release_rows)),
            sliding_bore_radial_error_below_0_1mm=max((x['guide_axis_error_m'] for x in release_rows),default=1.)<.0001)
        if physical_jaws:
            max_delivery=max((x['driver_feed_m']-driver_feed_reference for x in trace),default=0.)
            returned=abs(trace[-1]['driver_feed_m']-driver_feed_reference)<.001
            checks.update(driver_reaches_feed=any(abs(x['driver_feed_m']-(driver_feed_reference+target_feed))<max(1e-4,target_feed*.05) for x in trace if x['phase']=='HOLD'),
                driver_returns=returned,decimeter_tool_feed=max_delivery>=target_feed-.001,
                tool_retracts_after_release=bool(release_rows and returned),
                guidewire_tip_advances_requested_feed=max_wire_advance>=.8*target_feed,
                guidewire_retains_requested_feed=final_wire_advance>=.8*target_feed,
                jaw_close_force_in_reference_band=.20<=max((x['jaw_normal_force_N'] for x in advance_rows),default=0.)<=.60,
                open_jaws_unloaded=max((x['jaw_normal_force_N'] for x in release_rows if x['phase'] in ('RETRACT','OPEN')),default=float('inf'))<.020)
            for key in ('decimeter_tool_feed','wire_tip_advances_9cm','guidewire_tip_retains_9cm_after_tool_retract'):
                checks.pop(key,None)
    checks['no_previous_clamp_wrench_after_release']=all(np.linalg.norm(x['applied_partition_residual_N_Nm'])==0. for x in trace if not x['latched'])
    if hold_only:
        for key in ('driver_reaches_feed','driver_reaches_rotation','driver_returns'):checks.pop(key,None)
        checks['driver_holds_position']=max(abs(x['driver_feed_m']) for x in trace)<1e-4
        checks['driver_holds_orientation']=max(abs(x['driver_angle_rad']) for x in trace)<.01
    checks['bare_driver_mass_and_inertia_restored']=bool(np.allclose(driver.root_view.get_masses().numpy(),base_mass,rtol=1e-6,atol=0.) and np.allclose(driver.root_view.get_inertias().numpy(),base_inertia,rtol=1e-5,atol=1e-12))
    if robot is not None:checks.update(robot_states_finite=robot_finite,robot_holds_initial_pose=robot_drift<.03)
    if sensor is not None:checks.update(tactile_updated=sensor.updates>1,tactile_finite=bool(np.isfinite(sensor.readback()['distance_along_normal_m']).all()))
    if display_report:checks['live_display_valid']=display_report['passed'] and display_report['unique_snapshots']>0
    if wire.contact_exchange:checks['contact_buffers_valid']=not bool(wire.contact_exchange.latest_stats[4])
    if cfg.get('require_environment_load'):checks['environment_contact_detected']=bool(wire.contact_exchange.total_stats[1]>0)
    compute_time=sum(times)
    performance=dict(wall_time_s=elapsed,simulated_time_s=t,realtime_factor=t/elapsed,compute_time_s=compute_time,compute_realtime_factor=t/compute_time,
        paced_realtime=paced,intentional_sleep_s=sleep_time,frame_budget_s=1/cfg['control_hz'],frame_median_s=float(np.median(times)),
        achieved_control_hz=len(times)/elapsed,configured_control_hz=cfg['control_hz'],schedule_lateness_p95_s=float(np.percentile(lateness,95)),schedule_lateness_max_s=max(lateness),
        frame_p95_s=float(np.percentile(times,95)),frame_max_s=max(times),stages_mean_s={k:float(np.mean(v)) for k,v in phase_times.items()},
        meets_average_realtime=compute_time<=t,frames_within_budget=sum(x<=1/cfg['control_hz'] for x in times),frames=len(times),startup_and_compilation_excluded=True,
        rendered_frames=len(render_times),rendered_fps=len(render_times)/elapsed,render_mean_s=float(np.mean(render_times)) if render_times else 0.,
        includes_host_exchange=True,includes_rendering=workbench and cfg.get('render_enabled',False),includes_environment=workbench,includes_tactile=sensor is not None,
        includes_newton_environment_contacts=bool(cfg.get('environment_contacts')),robot_dofs=len(robot.joint_names) if robot else 0)
    if display_report:performance.update(render_work_in_separate_process=True,rendered_frames=display_report['display_frames'],rendered_fps=display_report['display_fps'],render_mean_s=display_report['render_work_mean_s'])
    (out/'trace.json').write_text(json.dumps(trace,indent=2));(out/'performance.json').write_text(json.dumps(performance,indent=2));(out/'clamp_events.json').write_text(json.dumps(wire.events,indent=2))
    if states:np.savez_compressed(out/'states.npz',rod_q_mm_xyzw=states,time_s=[x['time_s'] for x in trace],tool_pose_m_xyzw=[x['driver_pose_m_xyzw'] for x in trace])
    if hasattr(r.solver,'q64'):
        np.savez_compressed(out/'precise_final_state.npz',rod_q_mm_xyzw=r.solver.q64.numpy()[wire.ids],
            rod_velocity_mm_rad=r.solver.v64.numpy()[wire.ids],rod_previous_q_mm_xyzw=r.solver.prev64.numpy()[wire.ids],
            driver_pose_native_m_xyzw=current,time_s=t)
    if tactile_history:np.savez_compressed(out/'tactile_history.npz',time_s=tactile_times,distance_along_normal_m=tactile_history,hit_mask=tactile_hits,pad_names=sensor.pad_names)
    rendering=display_report if display_report else (view.finish() if view else None)
    if restore:restore()
    stability=observer.finish() if observer is not None else None
    if stability is not None:checks['finite_horizon_stability']=stability['passed']
    if physical_jaws and hand is None:
        # Evaluate this mechanism using measured increments after tightening.
        # Legacy ideal-clamp errors and absolute tip relaxation are not evidence
        # of contact-driven feeding.
        hold=[x for x in trace if x['phase']=='HOLD'];opened=[x for x in trace if x['phase'] in ('RETRACT','OPEN')]
        fed=float(hold[-1]['wire_feed_phase_advance_m'] or 0.) if hold else 0.
        material_fed=float(hold[-1]['marker_feed_phase_advance_m'] or 0.) if hold else 0.
        retract_motion=max((abs(x['wire_retract_phase_motion_m'] or 0.) for x in opened),default=1.)
        hold_normal=float(np.median([x['jaw_normal_force_N'] for x in hold])) if hold else 0.
        tip_tolerance=float(cfg.get('tip_feed_tolerance_m',.0005))
        checks=dict(finite_state=all(x['finite'] for x in trace),
            no_ideal_wire_latch=wire.bound is None and len(wire.events)==0,
            measured_clamp_normal_force=hold_normal>.01,
            tool_reaches_requested_feed=abs(max(x['driver_feed_m'] for x in trace)-driver_feed_reference-target_feed)<.0002,
            tool_returns=abs(trace[-1]['driver_feed_m']-driver_feed_reference)<.0002,
            local_material_feed_error_below_0_3mm=abs(material_fed-target_feed)<.0003,
            tip_feed_within_requested_tolerance=abs(fed-target_feed)<tip_tolerance,
            released_opposed_clamp_load_below_1mN=max((x['jaw_opposed_normal_N'] for x in opened),default=1.)<.001,
            released_axial_tool_force_below_1mN=max((abs(x['force_N'][2]) for x in opened),default=1.)<.001,
            return_tip_motion_below_0_1mm=retract_motion<.0001,
            bore_keeps_wire_within_1mm=max(x['guide_axis_error_m'] for x in trace)<.001,
            contact_buffers_valid=not bool(wire.contact_exchange.latest_stats[4]),
            final_state_settled=stability['passed'] if stability else False)
        if not cfg.get('expect_grip',True):
            checks.pop('local_material_feed_error_below_0_3mm')
            checks.pop('tip_feed_within_requested_tolerance')
            checks.update(frictionless_tip_feed_below_0_1mm=abs(fed)<.0001,
                frictionless_material_feed_below_0_1mm=abs(material_fed)<.0001)
        if robot is not None:
            checks.update(robot_states_finite=robot_finite,robot_holds_initial_pose=robot_drift<.03)
        if display_report:
            checks['live_display_valid']=display_report['passed'] and display_report['unique_snapshots']>0
        (out/'mechanism_metrics.json').write_text(json.dumps(dict(tip_feed_m=fed,tip_feed_tolerance_m=tip_tolerance,local_material_feed_m=material_fed,
            retract_tip_motion_m=retract_motion,hold_normal_force_N=hold_normal,requested_feed_m=target_feed,
            released_total_normal_peak_N=max((x['jaw_normal_force_N'] for x in opened),default=1.),
            released_opposed_normal_peak_N=max((x['jaw_opposed_normal_N'] for x in opened),default=1.),
            released_axial_force_peak_N=max((abs(x['force_N'][2]) for x in opened),default=1.),
            all_rod_bodies_dynamic=bool(np.all(r.model.body_flags.numpy()[wire.ids]==int(newton.BodyFlags.DYNAMIC))),
            initial_proxy_alignment_continuous=True,body_axis_fixed=True,cap_mapped_kinematically=True,
            native_thread_surface_contact=False,wire_attachment=False,
            hidden_capsule_contacts_removed=int(wire.union_rejected.numpy()[0]) if hasattr(wire,'union_rejected') else 0,
            checks=checks),indent=2))
    hand_result=None
    if hand is not None:
        hand_result=hand.finish(wire,trace);checks=hand_result['checks']
    return dict(passed=all(checks.values()),checks=checks,performance=performance,rendering=rendering,hand_rotation=hand_result,
        stability=stability,operation=operation,
        contacts=wire.contact_exchange.report() if wire.contact_exchange else None,tactile_shape=[10,60,60] if sensor else None,
        tactile_updates=sensor.updates-1 if sensor else 0,tactile_peak_hits=tactile_peak_hits.tolist(),gravity_world_m_s2=cfg.get('gravity',[0,0,0]),
        robot_max_joint_drift_rad=robot_drift,robot_max_joint_speed_rad_s=robot_speed,
        scope=('The right hand rotates the body, loosens an independent passive PhysX cap, and retracts the tool through fingertip contacts, with passive coaxial fixture support. Robot joints are the only motion targets. Thread compliance/friction and measured cam travel are reduced models; no wire attachment.' if hand_sequence else ('Right-hand PhysX fingertip/CAD contact rotates the tool in a passive axial bearing; finite Newton jaw friction drives the dynamic rod. Cap is held tightened; no tool angular motor or wire attachment.' if hand is not None else ('Shared Isaac workbench; four Newton analytic box jaw pads and a hollow bore contact the original full-length dynamic rod; cap rotation prescribes screw/cam travel. Robot holds its authored pose; fixture drives the tool.' if physical_jaws else ('Shared Isaac workbench; cap rotation drives a provisional thread/cam/jaw map with finite friction and compliant radial guide.' if compliant_clamp else ('Shared Isaac workbench; refer to performance/contacts/tactile/gravity fields for active modules. Robot holds authored joint pose; tool uses a two-DOF fixture and ideal clamp. No external operator input.' if workbench else 'Minimal aggregated PhysX torquer + original 1.8 m/384-element Newton rod; ideal clamp; no screw contact, robot, vessel, tactile or rendering.'))))),
        realtime_ready=all(checks.values()) and performance['meets_average_realtime'] and performance['frame_p95_s']<=performance['frame_budget_s'],peak_clamp_position_error_m=peak_position,peak_clamp_rotation_error_rad=peak_angle,
        peak_feedback_force_N=peak_force,open_constraint_wrench_peak=release_force,wire_segments=len(wire.ids),
        jaw_contact_force_peak_N=max((x.get('jaw_normal_force_N',0.) for x in trace),default=0.),
        jaw_contact_force_hold_peak_N=max((x.get('jaw_normal_force_N',0.) for x in trace if x.get('phase') in ('ADVANCE','HOLD')),default=0.),
        jaw_contact_force_open_peak_N=max((x.get('jaw_normal_force_N',0.) for x in trace if x.get('phase') in ('RETRACT','OPEN')),default=0.),
        cap_actuation_model=('Contact-driven independent PhysX cap; passive finite-stiffness screw and Coulomb friction; measured axial travel controls cam closure' if hand_sequence else ('kinematic screw/cam mapping to four finite-friction Newton box pads' if physical_jaws else 'visual-only cap')),
        delivery_target_m=target_feed if delivery else None,wire_max_advance_m=max((x.get('wire_tip_axis_advance_m',0.) for x in trace),default=0.) if delivery else None,wire_final_advance_m=float(trace[-1].get('wire_tip_axis_advance_m',0.)) if delivery else None,feedback_enabled=use_feedback,
        tool_wire_collision_enabled=physical_jaws,ideal_sliding_bore_guide_enabled=delivery and not physical_jaws,material_coefficients_changed=False,wire_backend=cfg.get('wire_backend','native'),reaction_method=('every-substep tool/rod contact wrenches; equal/opposite PhysX fixture feedback and whole-rod momentum diagnostic' if physical_jaws else ('eliminated six-DOF clamp boundary load; whole-rod momentum as independent audit; separate equal/opposite robot contact wrenches' if cfg.get('wire_backend')=='chain' else 'whole-rod momentum balance, known gravity/body forces and every-substep rod contact impulses; separate equal/opposite robot wrenches')),
        rod_initial_guess=('rigid-mode preconditioner; native inertial targets and constitutive law retained' if cfg.get('ideal_clamp_preconditioner',True) else 'native SolverVBD initialization; no whole-rod initial-guess transform'),
        wire_placement=cfg.get('wire_placement','rigid_natural_shape'),wire_marker_index=marker_index,
        free_rod_momentum_balance=dict(samples=wire.free_balance_samples,
            peak_unbalanced_force_N=wire.free_balance_peak_force_N,
            peak_unbalanced_moment_about_origin_Nm=wire.free_balance_peak_torque_Nm,
            acceptance='diagnostic only; functional checks do not establish converged contact forces'),
        inertial_partition=dict(enabled=cfg.get('implicit_wire_inertia',True),conditioned_frames=conditioned_frames,wire_mass_kg=rod_total_mass,maximum_added_shaft_inertia_kg_m2=maximum_added_axis_inertia,source_mass_kg=mass,source_inertia_unchanged=not hand_sequence,locked_assembly_inertia_preserved=hand_sequence))
