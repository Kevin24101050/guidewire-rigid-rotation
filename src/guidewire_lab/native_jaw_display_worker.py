"""Render live authoritative snapshots in Isaac; no second physics solve."""
import argparse,json,sys,time,traceback
from pathlib import Path
import numpy as np
from .native_jaw_transport import FrameMailbox


def main():
    p=argparse.ArgumentParser();p.add_argument('--metadata',type=Path,required=True);args=p.parse_args()
    meta=json.loads(args.metadata.read_text());cfg=dict(meta['config'],use_fabric=False,async_rendering=False,profile_render=False,render_diagnostics=False)
    out=Path(meta['output']);assets={k:Path(v) for k,v in meta['assets'].items()};report=dict(passed=False);app=None
    mailbox=FrameMailbox(out/'display_state.bin',len(meta['robot_paths']),meta['rod_bodies'])
    sys.argv=[sys.argv[0]]
    try:
        from isaacsim import SimulationApp
        import isaacsim
        resolution=cfg.get('render_resolution',[1280,720])
        app=SimulationApp(dict(headless=True,hide_ui=True,renderer='RayTracedLighting',width=resolution[0],height=resolution[1]),
            experience=str(Path(isaacsim.__file__).parent/'apps/isaacsim.exp.base.python.kit'))
        import omni.timeline,carb
        from pxr import UsdGeom,UsdPhysics,Gf
        from scipy.spatial.transform import Rotation
        from .isaac_jaw_view import open_workbench,attach_tool_visuals,WorkbenchView
        from .wire.material import segment_lengths
        stage,origin,flattened,meshes,hidden=open_workbench(app,assets,meta['grip_y_m'],out)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        body=UsdGeom.Xform.Define(stage,'/IdealBench/Torquer');tool_op=body.MakeMatrixXform();attach_tool_visuals(stage,flattened,meshes)
        cache=UsdGeom.XformCache();ops=[]
        for path in meta['robot_paths']:
            prim=stage.GetPrimAtPath(path);matrix=np.asarray(cache.GetLocalToWorldTransform(prim));scales=np.linalg.norm(matrix[:3,:3],axis=1)
            if not np.allclose(scales,1.,atol=1e-5) or np.linalg.det(matrix[:3,:3])<0:raise ValueError('Display requires audited metre-scale rigid-body transforms: '+path)
            xf=UsdGeom.Xformable(prim);op=xf.MakeMatrixXform();xf.SetResetXformStack(True);ops.append(op)
        frame=Rotation.from_quat(meta['frame_xyzw']);h=segment_lengths()
        def matrices(poses):
            values=np.tile(np.eye(4),(len(poses),1,1));values[:,:3,:3]=Rotation.from_quat(poses[:,3:]).as_matrix().transpose(0,2,1);values[:,3,:3]=poses[:,:3]
            return values
        def set_pose(op,value):op.Set(Gf.Matrix4d(*value.ravel().tolist()))
        def update(snapshot):
            for op,matrix in zip(ops,matrices(snapshot['robot'])):set_pose(op,matrix)
            set_pose(tool_op,matrices(snapshot['tool'][None,:])[0])
        latest=mailbox.snapshot();update(latest)
        carb.settings.get_settings().set_bool('/app/player/playSimulations',False)
        omni.timeline.get_timeline_interface().play()
        view=WorkbenchView(app,None,stage,origin,cfg,out);view.warm(latest['rod'],h,frame)
        mailbox.header[2]=1;start=None;work=[];ages=[];intervals=[];sim_times=[];sequences=[];last_wall=None;next_frame=None
        capture_stride=max(1,round(cfg.get('render_hz',30)/cfg.get('capture_hz',1)))
        while not mailbox.header[1]:
            snapshot=mailbox.snapshot()
            if snapshot is None or snapshot['time_s']<=0.:time.sleep(.001);continue
            if start is None:start=time.perf_counter();next_frame=start
            now=time.perf_counter()
            if next_frame>now:time.sleep(next_frame-now)
            if mailbox.header[1]:break
            latest=mailbox.snapshot() or snapshot;begin=time.perf_counter();update(latest)
            view.update_wire(latest['rod'],h,frame);view.render(latest['time_s'],capture=True)
            end=time.perf_counter();work.append(end-begin);ages.append(end-latest['published_wall']);sim_times.append(latest['time_s']);sequences.append(latest['sequence'])
            if last_wall is not None:intervals.append(end-last_wall)
            last_wall=end;next_frame+=1/cfg.get('render_hz',30)
            # A slow renderer drops outdated display frames; it never queues old
            # physics states or asks the physics process to wait.
            if next_frame<end-1/cfg.get('render_hz',30):next_frame=end
        elapsed=time.perf_counter()-start if start is not None else 0.
        rendering=view.finish()
        report=dict(passed=bool(work and rendering['capture_time_s']),display_frames=len(work),display_wall_time_s=elapsed,
            display_fps=len(work)/elapsed if elapsed else 0.,render_work_mean_s=float(np.mean(work)) if work else None,
            render_work_p95_s=float(np.percentile(work,95)) if work else None,render_work_max_s=max(work) if work else None,
            frame_interval_p95_s=float(np.percentile(intervals,95)) if intervals else None,
            snapshot_age_mean_s=float(np.mean(ages)) if ages else None,snapshot_age_p95_s=float(np.percentile(ages,95)) if ages else None,
            unique_snapshots=len(set(sequences)),last_simulated_time_s=sim_times[-1] if sim_times else None,
            authoritative_physics_in_this_process=False,source_scene=str(assets['scene']),rendering=rendering,
            note='Wall-clock display FPS and snapshot-to-render-completion age. These are not hardware/network input latency measurements.')
    except BaseException as e:
        report.update(error=repr(e),traceback=traceback.format_exc());mailbox.header[3]=1;print(report['traceback'],flush=True)
    finally:
        (out/'display_report.json').write_text(json.dumps(report,indent=2));mailbox.close()
        print('DISPLAY_RESULT '+json.dumps(report),flush=True)
    if app:app.close()
    return 0 if report['passed'] else 1

if __name__=='__main__':raise SystemExit(main())
