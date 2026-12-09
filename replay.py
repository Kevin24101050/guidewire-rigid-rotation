"""Isaac RTX close views of recorded native tool/rod states; no physics solve."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path)
    p.add_argument('--view',choices=['close','global','vessel','hand','control'],default='close')
    p.add_argument('--preview',action='store_true')
    p.add_argument('--eye',nargs=3,type=float);p.add_argument('--target',nargs=3,type=float)
    args=p.parse_args();global_view=args.view=='global'
    root=Path(__file__).resolve().parent;sys.path.insert(0,str(root/'src'))
    source=args.run.resolve();meta=json.loads((source/'display_metadata.json').read_text())
    cfg=dict(meta['config'],use_fabric=False,render_resolution=[800,448],render_hz=5,capture_hz=5,
        visual_tip_marker_radius_m=.001,visual_tip_marker_color=[1.,.08,.05],profile_render=False,render_diagnostics=False)
    if global_view:
        cfg.update(render_resolution=[1920,1080],render_hz=10,capture_hz=10,visual_tip_marker_radius_m=.0025)
    states=np.load(source/'states.npz');trace=json.loads((source/'trace.json').read_text())
    robot_states=np.load(source/'robot_states.npz') if (source/'robot_states.npz').exists() else None
    cap_states=np.load(source/'cap_states.npz') if meta.get('independent_cap') else None
    if robot_states is not None and (len(robot_states['time_s'])!=len(trace) or not np.allclose(robot_states['time_s'],states['time_s'])):
        raise ValueError('Robot and wire recordings must share exactly the same time samples')
    if cap_states is not None and not np.array_equal(cap_states['time_s'],states['time_s']):
        raise ValueError('Cap and wire recordings must share exactly the same time samples')
    if cfg.get('video_fps'):
        cfg.update(render_hz=cfg['video_fps'],capture_hz=cfg['video_fps'])
    if args.view=='control':cfg.update(render_resolution=[800,600],render_hz=5,capture_hz=5,video_fps=5,camera_render_mode='RealTimePathTracing')
    out=source/('global_view' if global_view else (args.view+'_view' if args.view in ('vessel','hand','control') else 'close_views'));out.mkdir(exist_ok=True)
    sys.argv=[sys.argv[0]]
    from isaacsim import SimulationApp
    import isaacsim
    app=SimulationApp(dict(headless=True,hide_ui=True,renderer='RayTracedLighting',width=cfg['render_resolution'][0],height=cfg['render_resolution'][1]),
        experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
    import omni.timeline,carb
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade,Sdf,Gf
    from scipy.spatial.transform import Rotation
    from guidewire_lab.isaac_jaw_view import open_workbench,attach_tool_visuals,WorkbenchView
    from guidewire_lab.native_jaw_transport import FrameMailbox
    from guidewire_lab.wire.material import segment_lengths
    from isaacsim.core.utils.viewports import set_camera_view
    assets={k:Path(v) for k,v in meta['assets'].items()}
    stage,origin,flattened,meshes,hidden=open_workbench(app,assets,meta['grip_y_m'],out)
    vessel_material=UsdShade.Material.Define(stage,'/IdealBench/TransparentVessel')
    shader=UsdShade.Shader.Define(stage,'/IdealBench/TransparentVessel/Surface');shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.15,.75,.9))
    shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(.28)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.7)
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
    vessel_material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith('/LongBench/Vessel') and prim.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(vessel_material)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
    body=UsdGeom.Xform.Define(stage,'/IdealBench/Torquer');tool_op=body.MakeMatrixXform()
    visual_paths=attach_tool_visuals(stage,flattened,meshes)
    cap_op=None
    if cap_states is not None:
        from guidewire_lab.dynamic_cap import independent_cap_visual
        cap,_=independent_cap_visual(stage,visual_paths[2]);cap_op=cap.MakeMatrixXform()
    def set_pose(op,pose):
        matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix().T;matrix[3,:3]=pose[:3]
        op.Set(Gf.Matrix4d(*matrix.ravel().tolist()))
    background=None
    if robot_states is None:
        mailbox=FrameMailbox(source/'display_state.bin',len(meta['robot_paths']),meta['rod_bodies'])
        background=mailbox.snapshot();mailbox.close()
    robot_ops=[]
    initial_robot=robot_states['poses_m_xyzw'][0] if robot_states is not None else background['robot']
    if cap_op is not None:set_pose(cap_op,cap_states['poses_m_xyzw'][0])
    for path,pose in zip(meta['robot_paths'],initial_robot):
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));op=xf.MakeMatrixXform();xf.SetResetXformStack(True);set_pose(op,pose);robot_ops.append(op)
    carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
    omni.timeline.get_timeline_interface().play()
    frame=Rotation.from_quat(meta['frame_xyzw']);h=segment_lengths()
    global_camera=None
    if global_view:
        bounds=[];bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'],useExtentsHint=False)
        for prim in stage.Traverse():
            path=str(prim.GetPath())
            if not prim.IsA(UsdGeom.Gprim) or not any(path.startswith(root) for root in ['/marvin/','/Table/Top','/LongBench/Vessel/']):continue
            if UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
            bound=bbox.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bound.IsEmpty():
                low_prim=np.array(bound.GetMin());high_prim=np.array(bound.GetMax())
                # Imported robot roots also contain a 50 m ground plane.
                # Frame the apparatus, excluding that background geometry.
                if np.isfinite(low_prim).all() and np.max(high_prim-low_prim)<3.:
                    bounds.extend([low_prim,high_prim])
        points=frame.apply(states['rod_q_mm_xyzw'][:,:,:3].reshape(-1,3)/1000.)
        bounds.extend([points.min(0),points.max(0)])
        bounds=np.asarray(bounds);low=bounds.min(0);high=bounds.max(0);center=(low+high)*.5
        direction=np.array([1.,-1.35,.85]);direction/=np.linalg.norm(direction)
        right=np.cross([0.,0.,1.],direction);right/=np.linalg.norm(right);up=np.cross(direction,right)
        corners=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]])-center
        depth=corners@direction
        distance=max(np.max(depth+np.abs(corners@right)/(.5*36./38.*.88)),
                     np.max(depth+np.abs(corners@up)/(.5*20.25/38.*.88)))
        eye=center+direction*distance;target=center
        if args.eye is not None:eye=np.asarray(args.eye)-origin
        if args.target is not None:target=np.asarray(args.target)-origin
        cfg['camera_eye_world']=(eye+origin).tolist();cfg['camera_target_world']=(target+origin).tolist()
        global_camera=(eye,target)
        (out/'camera.json').write_text(json.dumps(dict(eye_world=cfg['camera_eye_world'],target_world=cfg['camera_target_world'],
            framed_world_bounds=[(low+origin).tolist(),(high+origin).tolist()],resolution=cfg['render_resolution']),indent=2))
    view=WorkbenchView(app,None,stage,origin,cfg,out)
    view.warm(states['rod_q_mm_xyzw'][0],h,frame)
    import imageio.v2 as iio
    from PIL import Image,ImageDraw,ImageFont
    font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(font_path,18) if Path(font_path).exists() else ImageFont.load_default()
    fps=10 if global_view else cfg.get('video_fps',5);indices=np.arange(0,len(trace),max(1,round(cfg['control_hz']/fps)))
    if args.preview:indices=np.array([min(range(len(trace)),key=lambda i:abs(trace[i]['time_s']-11.1))])
    reference=next((row for row in trace if row['phase']=='ADVANCE'),trace[0])
    reference_tip=states['rod_q_mm_xyzw'][trace.index(reference),-1,2]/1000.
    captured=[]
    video_name='guidewire_global.mp4' if global_view else 'torquer_and_vessel.mp4'
    if args.view=='vessel':video_name='wire_vessel.mp4'
    if args.view=='hand':video_name='hand_motion.mp4'
    if args.view=='control':video_name='hand_control_scene.mp4'
    if args.preview:video_name='preview.mp4'
    with iio.get_writer(str(out/video_name),fps=fps,codec='libx264',quality=8,macro_block_size=2) as writer:
        for index in indices:
            if robot_states is not None:
                for op,pose in zip(robot_ops,robot_states['poses_m_xyzw'][index]):set_pose(op,pose)
            if cap_op is not None:set_pose(cap_op,cap_states['poses_m_xyzw'][index])
            row=trace[index];native=states['tool_pose_m_xyzw'][index]
            tool=np.r_[frame.apply(native[:3]),(frame*Rotation.from_quat(native[3:])*frame.inv()).as_quat()]
            set_pose(tool_op,tool);view.update_wire(states['rod_q_mm_xyzw'][index],h,frame)
            tool_center=tool[:3]+np.array([0.,-.014,0.])
            cameras=[(tool_center+np.array([.085,-.065,.060]),tool_center),
                (np.array([.58,-.10,.04])-origin,np.array([.44,-.025,-.208])-origin)]
            if global_view:cameras=[global_camera]
            elif args.view=='vessel':cameras=[cameras[1]]
            elif args.view=='hand':cameras=[(np.asarray(cfg['camera_eye_world'])-origin,np.asarray(cfg['camera_target_world'])-origin)]
            if args.view=='control':
                wide=tool_center+np.array([0.,-.010,.025]);close=tool_center+np.array([0.,0.,.005])
                cameras=[(wide+np.array([.230,-.210,.190]),wide),(close+np.array([-.085,.105,.080]),close)]
            panels=[]
            for eye,target in cameras:
                set_camera_view(eye=eye,target=target,camera_prim_path='/IdealBench/Camera')
                for _ in range(2):view.render(row['time_s'],capture=False)
                view.render(row['time_s'],capture=True)
                panels.append(view.captures.pop());view.capture_times.pop()
            image=Image.fromarray(np.concatenate(panels,axis=1));draw=ImageDraw.Draw(image)
            draw.rectangle((0,0,image.width,58),fill=(18,22,29))
            label='GLOBAL VIEW' if global_view else ('VESSEL' if args.view=='vessel' else ('HAND' if args.view=='hand' else 'TORQUER'))
            draw.text((12,7),f"{label} | {row['phase']} | t = {row['time_s']:.2f} s",font=font,fill='white')
            draw.text((12,31),f"cap {np.rad2deg(row['screw_angle_target_rad']):.1f} deg | clamp load {row['jaw_normal_force_N']:.3f} N",font=font,fill=(255,201,99))
            if 'tool_rotation_from_hold_rad' in row:
                draw.rectangle((0,28,image.width,58),fill=(18,22,29))
                draw.text((12,31),f"Tool {np.rad2deg(row['tool_rotation_from_hold_rad']):+.2f} deg | wire at clamp {np.rad2deg(row['wire_clamp_spin_rad']):+.2f} | distal {np.rad2deg(row['wire_tip_spin_rad']):+.2f}",font=font,fill=(255,201,99))
            feed=1000.*(states['rod_q_mm_xyzw'][index,-1,2]/1000.-reference_tip)
            draw.text((812,7),'Recorded guidewire trajectory' if global_view else 'VESSEL | recorded guidewire trajectory',font=font,fill='white')
            draw.text((812,31),f'tip feed {feed:.2f} mm | playback at simulation time',font=font,fill=(255,224,110))
            if args.view=='control':
                chinese=ImageFont.truetype(str(root/'outputs/cycle_init/msyh.ttc'),20)
                draw.rectangle((0,0,image.width,68),fill=(18,22,29))
                phase=row.get('hand_phase',row['phase'])
                draw.text((12,5),f"HAND CONTROL | {phase} | {row['time_s']:.2f} s",font=font,fill='white')
                draw.text((812,5),'FINGERTIP CLOSE-UP | measured physics states',font=font,fill='white')
                draw.text((12,36),'Full dynamic wire | task stops disabled | not acceptance',font=font,fill=(255,201,99))
                draw.text((812,36),f"Body {np.rad2deg(row.get('tool_rotation_from_hold_rad',0)):+.2f} deg | cap relative {np.rad2deg(row.get('cap_unscrew_angle_rad',0)):+.2f} deg",font=font,fill=(255,201,99))
            writer.append_data(np.asarray(image))
            if row['time_s']>=11. and not captured:
                image.save(out/'delivered.png');captured.append(index)
            if args.preview:image.save(out/'preview.png')
    report=dict(source_run=str(source),physics_advanced=False,view=args.view,preview=args.preview,frames=len(indices),fps=fps,
        guidewire_and_tool='recorded authoritative states',robot='recorded authoritative body poses' if robot_states is not None else 'held background from final recorded pose',
        thread_cam='same angle/travel mapping as physics',wire_visual_radius_m=cfg['visual_wire_radius_m'],
        tip_visual_marker_radius_m=cfg['visual_tip_marker_radius_m'],vessel_visual_opacity=.28,
        source_states_sha256=hashlib.sha256((source/'states.npz').read_bytes()).hexdigest())
    if robot_states is not None:report['source_robot_states_sha256']=hashlib.sha256((source/'robot_states.npz').read_bytes()).hexdigest()
    if cap_states is not None:report['source_cap_states_sha256']=hashlib.sha256((source/'cap_states.npz').read_bytes()).hexdigest()
    if cap_states is not None:report['thread_cam']='Recorded independent cap pose; no time-based cap animation'
    (out/('preview_report.json' if args.preview else 'replay_report.json')).write_text(json.dumps(report,indent=2))
    print('REPLAY_COMPLETE',out,flush=True);app.close()

if __name__=='__main__':main()
