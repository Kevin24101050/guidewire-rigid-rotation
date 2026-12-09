"""Latest-state mailbox: visualization never owns or advances physics."""
from pathlib import Path
import json,os,subprocess,sys,time
import numpy as np
ACTIVE_DISPLAYS=[]


def close_displays():
    errors=[]
    for display in list(ACTIVE_DISPLAYS):
        try:display.finish()
        except Exception as e:errors.append(repr(e))
    if errors:raise RuntimeError('; '.join(errors))


class FrameMailbox:
    def __init__(self,path,robot_bodies,rod_bodies,*,create=False):
        self.robot_bodies=robot_bodies;self.rod_bodies=rod_bodies
        self.payload_size=2+robot_bodies*7+7+rod_bodies*7+10
        self.memory=np.memmap(path,dtype=np.float64,mode='w+' if create else 'r+',shape=(16+self.payload_size,))
        self.header=self.memory[:16].view(np.uint64);self.payload=self.memory[16:]
        if create:self.memory[:]=0
    def publish(self,t,robot,tool,rod,hits):
        seq=int(self.header[0]);self.header[0]=seq+1
        self.payload[0]=t;self.payload[1]=time.perf_counter();offset=2
        for value,count in ((robot,self.robot_bodies*7),(tool,7),(rod,self.rod_bodies*7),(hits,10)):
            self.payload[offset:offset+count]=np.asarray(value).ravel();offset+=count
        self.header[0]=seq+2
    def snapshot(self):
        for _ in range(4):
            before=int(self.header[0])
            if before==0 or before%2:continue
            data=self.payload.copy()
            if int(self.header[0])!=before:continue
            offset=2;robot=data[offset:offset+self.robot_bodies*7].reshape(self.robot_bodies,7);offset+=self.robot_bodies*7
            tool=data[offset:offset+7];offset+=7;rod=data[offset:offset+self.rod_bodies*7].reshape(self.rod_bodies,7);offset+=self.rod_bodies*7
            return dict(sequence=before,time_s=float(data[0]),published_wall=float(data[1]),robot=robot,tool=tool,rod=rod,hits=data[offset:offset+10])
        return None
    def close(self):
        self.header=None;self.payload=None
        self.memory._mmap.close()


class LiveDisplay:
    def __init__(self,stage,robot,cfg,assets,out,grip_y,initial_robot,initial_tool,initial_rod,frame):
        from pxr import UsdPhysics
        self.out=out;self.cfg=cfg;self.log=(out/'display_worker.log').open('w')
        candidates={p.GetName():str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith('/marvin')}
        paths=[candidates[n] for n in robot.body_names]
        self.mailbox=FrameMailbox(out/'display_state.bin',len(paths),len(initial_rod),create=True)
        self.mailbox.publish(0.,initial_robot,initial_tool,initial_rod,np.zeros(10))
        metadata=dict(config=cfg,assets={k:str(v) for k,v in assets.items()},robot_paths=paths,rod_bodies=len(initial_rod),grip_y_m=grip_y,
                      frame_xyzw=frame.as_quat().tolist(),output=str(out))
        meta=out/'display_metadata.json';meta.write_text(json.dumps(metadata,indent=2))
        env=os.environ.copy();env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get('PYTHONPATH','')
        self.process=subprocess.Popen([sys.executable,'-u','-m','guidewire_lab.native_jaw_display_worker','--metadata',str(meta)],cwd=str(out.parents[1]),env=env,
            stdout=self.log,stderr=subprocess.STDOUT)
        self.closed=False;ACTIVE_DISPLAYS.append(self)
        deadline=time.monotonic()+90.
        while not self.mailbox.header[2]:
            if self.process.poll() is not None or self.mailbox.header[3]:raise RuntimeError('Display initialization failed; see display_worker.log')
            if time.monotonic()>deadline:
                self.process.terminate();raise RuntimeError('Display initialization exceeded 90 s')
            time.sleep(.05)
        self.started=False
    def publish(self,t,robot,tool,rod,hits):
        if self.process.poll() is not None:raise RuntimeError('Display worker exited during physics run')
        self.mailbox.publish(t,robot,tool,rod,hits);self.started=True
    def finish(self):
        if self.closed:return self.result
        self.mailbox.header[1]=1
        try:self.process.wait(timeout=30.)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:self.process.wait(timeout=5.)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
            raise RuntimeError('Display worker did not shut down')
        finally:
            self.log.close();self.mailbox.close();self.closed=True;ACTIVE_DISPLAYS.remove(self)
        path=self.out/'display_report.json'
        if not path.exists():raise RuntimeError('Display produced no report')
        result=json.loads(path.read_text());result['process_exit_code']=self.process.returncode
        if not result.get('passed') or self.process.returncode!=0:raise RuntimeError('Display worker failed; see display_report.json')
        self.result=result;return result
