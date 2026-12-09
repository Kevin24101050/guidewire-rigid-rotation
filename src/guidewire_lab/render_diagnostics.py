"""Opt-in measurements using Kit's own CPU/GPU profiler and NVIDIA telemetry."""
import json,subprocess,threading,time


class RenderDiagnostics:
    def __init__(self,out):
        import carb.profiler,carb.settings
        import omni.hydra.engine.stats
        self.out=out;self.start=time.perf_counter();self.stop=threading.Event();self.telemetry=[];self.errors=[]
        self.frames=(out/'native_render_frames.jsonl').open('w')
        self.settings=carb.settings.get_settings();self.old_gpu=self.settings.get('/profiler/enabled')
        self.settings.set_bool('/profiler/enabled',True)
        self.cpu=None;self.monitor=None;self.engine=None
        try:
            self.cpu=carb.profiler.acquire_profiler_interface(plugin_name='carb.profiler-mux.plugin')
            self.old_mask=self.cpu.get_capture_mask();self.cpu.set_capture_mask(0xFFFFFFFFFFFFFFFF)
            self.monitor=carb.profiler.acquire_profile_monitor_interface()
        except Exception as e:self.errors.append('CPU profiler: '+repr(e))
        try:self.engine=omni.hydra.engine.stats.HydraEngineStats('','')
        except Exception as e:self.errors.append('GPU profiler: '+repr(e))
        self.thread=threading.Thread(target=self.sample_telemetry,daemon=True);self.thread.start()

    def sample_telemetry(self):
        query='timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,clocks.mem,temperature.gpu,pstate'
        while not self.stop.is_set():
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
                self.telemetry.append(dict(wall_s=time.perf_counter()-self.start,values=result.stdout.strip(),error=result.stderr.strip()))
            except Exception as e:self.errors.append('Telemetry: '+repr(e))
            self.stop.wait(.25)

    def record(self,frame,update_s,prepare_s,readback_s):
        row=dict(frame=frame,wall_s=time.perf_counter()-self.start,app_update_s=update_s,prepare_s=prepare_s,readback_s=readback_s)
        if self.monitor:
            try:
                events=self.monitor.get_last_profile_events()
                row['cpu_main']=[dict(name=n['name'],ms=n['duration'],indent=n['indent']) for n in events.get_profile_events(events.get_main_thread_id()) if n['duration']>=.05]
            except Exception as e:
                self.errors.append('CPU sample: '+repr(e));self.monitor=None
        if self.engine:
            try:
                row['gpu']=[[dict(name=n['name'],ms=n['duration'],indent=n['indent']) for n in nodes if n['duration']>=.01] for nodes in self.engine.get_gpu_profiler_result()]
            except Exception as e:
                self.errors.append('GPU sample: '+repr(e));self.engine=None
        self.frames.write(json.dumps(row)+'\n');self.frames.flush()

    def finish(self):
        self.stop.set();self.thread.join(timeout=3);self.frames.close()
        if self.cpu:self.cpu.set_capture_mask(self.old_mask)
        self.settings.set_bool('/profiler/enabled',bool(self.old_gpu))
        (self.out/'gpu_telemetry.json').write_text(json.dumps(dict(query='timestamp,gpu_util_pct,memory_controller_util_pct,used_MiB,total_MiB,power_W,SM_MHz,mem_MHz,temp_C,pstate',samples=self.telemetry,errors=self.errors),indent=2))
