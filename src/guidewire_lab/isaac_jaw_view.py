"""Runtime-only Isaac workbench assembly and measured RTX visualization."""
import json,time
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdPhysics,UsdLux,UsdShade,Gf,Sdf,Vt
from .assets import open_scene
from .scene_origin import rebase_world


def open_workbench(app,assets,grip_y,out):
    stage=open_scene(assets['scene'],app)
    root=stage.GetPrimAtPath('/GuidewireDemo/Torquer')
    matrix=UsdGeom.XformCache().GetLocalToWorldTransform(root)
    # The minimal fixture uses the authored world Y shaft. Reject unsupported
    # source orientations instead of silently moving CAD away from physics.
    if not np.allclose(np.asarray(matrix)[:3,:3],np.eye(3),atol=1e-6):
        raise ValueError('Workbench torquer orientation requires a transformed fixture')
    origin=matrix.Transform(Gf.Vec3d(0.,grip_y,0.))
    report=rebase_world(stage,list(origin));(out/'scene_origin.json').write_text(json.dumps(report,indent=2))
    flattened=stage.Flatten();cache=UsdGeom.XformCache();meshes=[]
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh):meshes.append((str(prim.GetPath()),cache.GetLocalToWorldTransform(prim)))
    if not meshes:raise ValueError('Missing source torquer CAD')
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
    UsdGeom.Imageable(root).MakeInvisible()
    hidden=[]
    for path in ('/GentleLayout/InitialGuidewire','/GuidewireLab/Guidewire','/LiveContact'):
        prim=stage.GetPrimAtPath(path)
        if prim:
            # Auto-created ancestor prims can be untyped. Their visibility
            # attribute is ignored by Hydra until the parent is Imageable.
            if not prim.IsA(UsdGeom.Imageable):
                prim=UsdGeom.Xform.Define(stage,path).GetPrim()
            UsdGeom.Imageable(prim).MakeInvisible();hidden.append(path)
    return stage,np.asarray(origin),flattened,meshes,hidden


def attach_tool_visuals(stage,flattened,meshes):
    paths=[]
    for i,(source,matrix) in enumerate(meshes):
        if i==2:
            cap=UsdGeom.Xform.Define(stage,'/IdealBench/Torquer/CapMotion')
            UsdGeom.Xformable(cap.GetPrim()).AddRotateYOp().Set(0.)
            UsdGeom.Xformable(cap.GetPrim()).AddTranslateOp().Set(Gf.Vec3d(0.,0.,0.))
            path=f'/IdealBench/Torquer/CapMotion/CAD_{i}'
        else:
            path=f'/IdealBench/Torquer/CAD_{i}'
        Sdf.CopySpec(flattened,source,stage.GetSessionLayer(),path)
        prim=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim)
        xf.MakeMatrixXform().Set(matrix);xf.SetResetXformStack(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        UsdGeom.Imageable(prim).MakeVisible();paths.append(path)
    return paths


class WorkbenchView:
    def __init__(self,app,sim,stage,origin,cfg,out):
        import omni.replicator.core as rep
        from isaacsim.core.utils.viewports import set_camera_view
        import carb
        self.rep=rep
        rep.orchestrator.set_capture_on_play(True)
        self.app=app;self.sim=sim;self.out=out;self.cfg=cfg;self.renders=0;self.captures=[];self.capture_times=[]
        cap_prim=stage.GetPrimAtPath('/IdealBench/Torquer/CapMotion')
        self.cap_rotation_op=UsdGeom.Xformable(cap_prim).GetOrderedXformOps()[0] if cap_prim and cap_prim.IsValid() else None
        self.cap_translation_op=UsdGeom.Xformable(cap_prim).GetOrderedXformOps()[1] if cap_prim and cap_prim.IsValid() else None
        self.jaw_visual_ops=[]
        # The hand-cap sequence replays independent measured cap poses and its
        # authored CAD already contains the jaws. These unit-cube debug proxies
        # are driven only by the scripted delivery animation below; leaving
        # them at their default transform would render meter-sized orange boxes.
        if cfg.get('torquer_physical_jaws') and cfg.get('operation')!='hand_cap_sequence':
            for i in range(4):
                jaw=UsdGeom.Cube.Define(stage,f'/IdealBench/Torquer/JawProxy_{i}')
                jaw.CreateSizeAttr(1.);jaw.CreateDisplayColorAttr([(.95,.48,.08)])
                jaw.GetPrim().SetCustomDataByKey('visualOnly',True)
                self.jaw_visual_ops.append(UsdGeom.Xformable(jaw.GetPrim()).MakeMatrixXform())
        # Physics is advanced only by SimulationContext.step, never app.update.
        carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
        carb.settings.get_settings().set_bool('/app/runLoops/main/rateLimitEnabled',False)
        carb.settings.get_settings().set_bool('/app/runLoops/present/rateLimitEnabled',False)
        carb.settings.get_settings().set_bool('/rtx/ecoMode/enabled',False)
        carb.settings.get_settings().set_int('/app/renderer/sleepMsOnFocus',0)
        carb.settings.get_settings().set_int('/app/renderer/sleepMsOutOfFocus',0)
        carb.settings.get_settings().set_bool('/app/renderer/skipWhileMinimized',False)
        carb.settings.get_settings().set_int('/omni/replicator/RTSubframes',0)
        self.profiler=None
        if cfg.get('profile_render'):
            import cProfile
            self.profiler=cProfile.Profile()
        self.transparent_collision_proxy_count=0
        opacity=float(cfg.get('robot_collision_opacity',.25))
        if opacity<1.:
            material=UsdShade.Material.Define(stage,'/IdealBench/RobotCollisionProxyMaterial')
            shader=UsdShade.Shader.Define(stage,'/IdealBench/RobotCollisionProxyMaterial/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.58,.60,.63))
            shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
            shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.85)
            shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0.)
            shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
            for prim in stage.Traverse():
                if prim.GetPath().HasPrefix(Sdf.Path('/marvin')) and prim.IsA(UsdGeom.Mesh) and prim.GetName()=='DynamicsCollisionConvex':
                    UsdShade.MaterialBindingAPI(prim).Bind(material)
                    UsdGeom.Gprim(prim).CreateDisplayOpacityAttr([opacity])
                    self.transparent_collision_proxy_count+=1
        camera=UsdGeom.Camera.Define(stage,'/IdealBench/Camera');camera.CreateFocalLengthAttr(38.)
        camera.CreateHorizontalApertureAttr(36.);camera.CreateVerticalApertureAttr(20.25);camera.CreateClippingRangeAttr(Gf.Vec2f(.001,100.))
        camera_eye=np.asarray(cfg.get('camera_eye_world',[2.6,-3.7,1.75]),float)-origin
        camera_target=np.asarray(cfg.get('camera_target_world',[.4,-.85,-.32]),float)-origin
        set_camera_view(eye=camera_eye,target=camera_target,camera_prim_path=str(camera.GetPath()))
        light=UsdLux.DomeLight.Define(stage,'/IdealBench/Dome');light.CreateIntensityAttr(500.)
        self.product=rep.create.render_product(str(camera.GetPath()),tuple(cfg.get('render_resolution',[1280,720])))
        self.product.hydra_texture.set_async(cfg.get('async_rendering',False))
        # A render product has its own RTX mode. SimulationApp's renderer
        # setting does not guarantee that camera products inherit that mode.
        rp=stage.GetPrimAtPath(self.product.path)
        settings=carb.settings.get_settings()
        def audit():
            return dict(global_mode=settings.get('/rtx/rendermode'),product_mode=rp.GetAttribute('omni:rtx:rendermode').Get() if rp.HasAttribute('omni:rtx:rendermode') else None,
                        product_attributes={a.GetName():str(a.Get()) for a in rp.GetAttributes() if any(s in a.GetName().lower() for s in ('rtx','render','sample','spp'))})
        self.render_mode_audit=dict(before=audit(),requested=cfg.get('camera_render_mode'))
        if cfg.get('camera_render_mode'):
            rp.CreateAttribute('omni:rtx:rendermode',Sdf.ValueTypeNames.Token).Set(cfg['camera_render_mode'])
        self.render_mode_audit['after']=audit()
        self.render_mode_audit['scene_render_products']=[dict(path=str(p.GetPath()),mode=p.GetAttribute('omni:rtx:rendermode').Get() if p.HasAttribute('omni:rtx:rendermode') else None,
            samples=p.GetAttribute('omni:rtx:pt:samplesPerPixel').Get() if p.HasAttribute('omni:rtx:pt:samplesPerPixel') else None,
            cameras=[str(t) for t in p.GetRelationship('camera').GetTargets()]) for p in stage.Traverse() if p.GetTypeName()=='RenderProduct']
        if cfg.get('disable_unused_viewports',False):
            from omni.kit.viewport.utility import get_active_viewport
            viewport=get_active_viewport()
            if viewport:
                self.render_mode_audit['disabled_editor_viewport']=True
                viewport.updates_enabled=False
        (out/'render_mode_audit.json').write_text(json.dumps(self.render_mode_audit,indent=2))
        self.ann=rep.AnnotatorRegistry.get_annotator('rgb',device='cuda');self.ann.attach([self.product])
        self.tube=UsdGeom.Mesh.Define(stage,'/IdealBench/WireTube');self.tube.CreateSubdivisionSchemeAttr('none');self.tube.CreateDoubleSidedAttr(True)
        self.tube.CreateDisplayColorAttr([(1.,.68,.03)]);self.sides=8;self.count=None
        self.tip_marker=UsdGeom.Sphere.Define(stage,'/IdealBench/WireTipMarker')
        self.tip_marker.CreateRadiusAttr(float(cfg.get('visual_tip_marker_radius_m',.0025)))
        self.tip_marker.CreateDisplayColorAttr([tuple(cfg.get('visual_tip_marker_color',(0.05,.9,1.)))])
        UsdGeom.Imageable(self.tip_marker.GetPrim()).MakeVisible()
        marker_material=UsdShade.Material.Define(stage,'/IdealBench/TipMarkerMaterial')
        marker_shader=UsdShade.Shader.Define(stage,'/IdealBench/TipMarkerMaterial/Surface')
        marker_shader.CreateIdAttr('UsdPreviewSurface')
        marker_color=Gf.Vec3f(*cfg.get('visual_tip_marker_color',(0.05,.9,1.)))
        marker_shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(marker_color)
        marker_shader.CreateInput('emissiveColor',Sdf.ValueTypeNames.Color3f).Set(marker_color*.3)
        marker_shader.CreateOutput('surface',Sdf.ValueTypeNames.Token)
        marker_material.CreateSurfaceOutput().ConnectToSource(marker_shader.ConnectableAPI(),'surface')
        UsdShade.MaterialBindingAPI.Apply(self.tip_marker.GetPrim()).Bind(marker_material)
        self.tip_marker_translate=UsdGeom.Xformable(self.tip_marker.GetPrim()).AddTranslateOp()
        self.render_stride=round(cfg['control_hz']/cfg.get('render_hz',60))
        if self.render_stride<1 or cfg['control_hz']%cfg.get('render_hz',60):raise ValueError('render_hz must divide control_hz')
        self.capture_stride=max(1,round(cfg.get('render_hz',60)/cfg.get('capture_hz',1)))
        self.pending_capture=[]
        self.render_breakdown=[]
        self.diagnostics=None

    def start_diagnostics(self):
        from .render_diagnostics import RenderDiagnostics
        self.diagnostics=RenderDiagnostics(self.out)

    def update_wire(self,q,h,frame):
        tangents=Rotation.from_quat(q[:,3:]).apply(np.tile([0.,0.,1.],(len(q),1)))
        starts=q[:,:3]/1000.-tangents*h[:,None]/2;ends=q[:,:3]/1000.+tangents*h[:,None]/2
        points=frame.apply(np.vstack([starts[0],.5*(ends[:-1]+starts[1:]),ends[-1]]))
        if self.count is None:
            self.count=len(points);faces=[]
            for k in range(len(points)-1):
                for j in range(self.sides):
                    a=k*self.sides+j;b=k*self.sides+(j+1)%self.sides;c=(k+1)*self.sides+j;d=(k+1)*self.sides+(j+1)%self.sides
                    faces.extend([a,b,c,b,d,c])
            self.tube.CreateFaceVertexCountsAttr([3]*(len(faces)//3));self.tube.CreateFaceVertexIndicesAttr(faces)
        tangent=np.gradient(points,axis=0);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
        reference=np.tile([1.,0.,0.],(len(points),1));reference[abs(tangent[:,0])>.9]=[0.,1.,0.]
        u=np.cross(tangent,reference);u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(tangent,u);theta=np.arange(self.sides)*2*np.pi/self.sides
        vertices=(points[:,None,:]+float(self.cfg.get('visual_wire_radius_m',.000445))*(u[:,None,:]*np.cos(theta)[None,:,None]+v[:,None,:]*np.sin(theta)[None,:,None])).reshape(-1,3).astype(np.float32)
        self.tube.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        self.tip_marker_translate.Set(Gf.Vec3d(*points[-1].tolist()))

    def render(self,t,capture=True):
        if self.cap_rotation_op is not None and self.cfg.get('operation') in ('decimeter_delivery','hand_rotation','hand_delivery','hand_bimanual_rolling'):
            seq=self.cfg.get('delivery_sequence',{})
            if self.cfg.get('torquer_physical_jaws'):
                tighten=float(seq.get('tighten_end_s',seq.get('advance_start_s',1.)))
                release=float(seq.get('release_s',12.));unscrew=float(seq.get('unscrew_end_s',14.))
                def smooth01(x):
                    x=float(np.clip(x,0.,1.));return x**3*(10.-15.*x+6.*x*x)
                stop=float(seq.get('tighten_angle_rad',-2.*np.pi))
                if self.cfg.get('operation') in ('hand_rotation','hand_delivery','hand_bimanual_rolling'):angle=stop*smooth01(t/.5)
                elif t<tighten:angle=stop*smooth01(t/max(tighten,1.e-9))
                elif t<release:angle=stop
                else:angle=stop*(1.-smooth01((t-release)/max(unscrew-release,1.e-9)))
            else:
                t0=float(seq.get('release_s',12.));t1=float(seq.get('unscrew_end_s',14.))
                u=float(np.clip((t-t0)/(t1-t0),0.,1.));u=u**3*(10.-15.*u+6.*u*u)
                angle=float(seq.get('unscrew_angle_rad',-1.5707963267948966))*u
            self.cap_rotation_op.Set(float(np.rad2deg(angle)))
            if self.cap_translation_op is not None:
                travel=float(self.cfg.get('thread_pitch_m',0.00106))*angle/(2.*np.pi)
                self.cap_translation_op.Set(Gf.Vec3d(0.,travel,0.))
            if self.jaw_visual_ops:
                from .torquer_mechanism import evaluate_cap
                state=evaluate_cap(angle,self.cfg['torquer_source_parameters']);center_r=state.jaw_inner_radius_m+.00035
                jaw_y=float(self.cfg.get('jaw_visual_y_m',0.))
                for i,op in enumerate(self.jaw_visual_ops):
                    theta=i*np.pi/2.;center=[center_r*np.cos(theta),jaw_y,center_r*np.sin(theta)]
                    matrix=Gf.Matrix4d().SetScale(Gf.Vec3d(.0007,.0015,.0005))
                    matrix=matrix*Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,1,0),-np.rad2deg(theta)))
                    matrix.SetTranslateOnly(Gf.Vec3d(*center));op.Set(matrix)
        begin=time.perf_counter()
        if self.sim is not None:
            self.sim.physics_manager.pre_render()
            if self.cfg.get('use_fabric'):self.sim.physics_manager.forward()
        prepared=time.perf_counter()
        if self.profiler and self.renders<60:self.profiler.enable()
        self.app.update()
        pumped=time.perf_counter()
        if self.profiler:self.profiler.disable()
        self.renders+=1
        if capture:self.render_breakdown.append([prepared-begin,pumped-prepared])
        if capture and self.renders in (1,16):
            import carb
            settings=carb.settings.get_settings()
            print('RENDER_DIAGNOSTIC',self.renders,prepared-begin,pumped-prepared,{key:settings.get(key) for key in ('/app/runLoops/main/rateLimitEnabled','/app/runLoops/main/rateLimitFrequency','/app/player/playSimulations','/rtx/ecoMode/enabled','/app/renderer/sleepMsOutOfFocus','/omni/replicator/RTSubframes','/omni/replicator/captureOnPlay')},flush=True)
        readback_time=0.
        if capture and (self.renders-1)%self.capture_stride==0:
            start=time.perf_counter();pixels=self.ann.get_data();pixels=pixels['data'] if isinstance(pixels,dict) else pixels
            if hasattr(pixels,'numpy'):pixels=pixels.numpy()
            if np.size(pixels)==0:raise RuntimeError('RTX rendered no pixels')
            self.captures.append(np.asarray(pixels)[:,:,:3].copy());self.capture_times.append(t)
            readback_time=time.perf_counter()-start;self.pending_capture.append(readback_time)
        if capture and self.diagnostics:self.diagnostics.record(self.renders,pumped-prepared,prepared-begin,readback_time)

    def warm(self,q,h,frame):
        self.update_wire(q,h,frame)
        for _ in range(40):self.render(0.,capture=False)
        # Material/annotator initialization and the first image allocation are
        # startup costs, not part of the sustained-loop benchmark.
        pixels=self.ann.get_data();pixels=pixels['data'] if isinstance(pixels,dict) else pixels
        if hasattr(pixels,'numpy'):pixels=pixels.numpy()
        if np.size(pixels)==0:raise RuntimeError('No warm-up camera pixels')
        self.renders=0
        self.render_frame_start=self.product.hydra_texture.get_frame_info().get('frame_number')

    def finish(self):
        from PIL import Image
        render_frame_end=self.product.hydra_texture.get_frame_info().get('frame_number')
        actual_camera_frames=(render_frame_end-self.render_frame_start) if self.render_frame_start is not None and render_frame_end is not None else None
        self.product.hydra_texture.set_async(False)
        if self.diagnostics:self.diagnostics.finish()
        if self.profiler:
            import pstats
            with (self.out/'render_profile.txt').open('w') as f:pstats.Stats(self.profiler,stream=f).sort_stats('cumulative').print_stats(40)
        if not self.captures:raise RuntimeError('No rendered workbench evidence')
        for i in sorted(set([0,len(self.captures)//2,len(self.captures)-1])):
            Image.fromarray(self.captures[i]).save(self.out/f'workbench_{self.capture_times[i]:06.2f}s.png')
        # Encoding is deliberately outside loop timing; RGB readback is included.
        import imageio.v2 as iio
        with iio.get_writer(str(self.out/'isaac_workbench.mp4'),fps=self.cfg.get('capture_hz',1),codec='libx264',quality=8,macro_block_size=8) as writer:
            for pixels in self.captures:writer.append_data(pixels)
        info=dict(render_frames=self.renders,transparent_robot_collision_proxy_count=self.transparent_collision_proxy_count,resolution=self.cfg.get('render_resolution',[1280,720]),requested_render_hz=self.cfg.get('render_hz',60),
                  async_rendering=self.cfg.get('async_rendering',False),camera_frame_counter_delta=actual_camera_frames,
                  camera_counter_note='Native frame identifier delta, not a count of unique displayed states.',
                  mean_prepare_app_update_s=np.mean(self.render_breakdown,axis=0).tolist(),
                  capture_hz=self.cfg.get('capture_hz',1),capture_time_s=self.capture_times,video_encoding_in_timed_loop=False,
                  rgb_readback_in_timed_loop=True,mean_rgb_readback_s=float(np.mean(self.pending_capture)))
        (self.out/'rendering.json').write_text(json.dumps(info,indent=2));return info
