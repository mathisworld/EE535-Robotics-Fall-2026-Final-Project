"""Separate acquisition mode. The default paper workflow does not import this module."""
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from assets import prepare_models,repo
from distribution import install_world as package, weights
from paths import ROOT,CONFIG_DIR,ASSETS,DATA,OPT,PORT,config,airsim_root,PRESETS
from collect_depth_split import commit_json
from f1_depth_pf import read
from bright_capture import connect

def apply(c,preset,dest):
    key="deep_night" if preset==PRESETS["deep_night"] else "day"
    receipt=dest.with_name(dest.stem+f"_{time.time_ns()}.json")
    cmd=f'ee535.Light "{(CONFIG_DIR/"illumination.json").as_posix()}" {key} "{receipt.as_posix()}"'
    if not c.simRunConsoleCommand(cmd):raise RuntimeError("Blocks rejected the runtime lighting command")
    deadline=time.monotonic()+30
    while not receipt.is_file() and time.monotonic()<deadline:time.sleep(.05)
    if not receipt.is_file():
        raise RuntimeError("The running Blocks binary did not acknowledge the runtime lighting command.")
    result=read(receipt)
    if result["preset"]!=key or "FlyingExampleMap" not in result["map"]:raise ValueError(result)
    commit_json(dest,result)

@contextmanager
def world(out,bright=False):
    out.mkdir(parents=True,exist_ok=True)
    exe=package()
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1",PORT))==0:raise RuntimeError(f"RPC port {PORT} is already occupied.")
    repo("AirSim",airsim_root())
    codec=ASSETS/"rpc_codec"
    if not (codec/"msgpack").is_dir():
        subprocess.run(["uv","pip","install","--target",str(codec),"msgpack==1.1.2"],check=True,cwd=ROOT)
    settings=out/"airsim_settings.json"
    packaged = exe.parent/"EE535"/"airsim_settings.json"
    if read(packaged)!=config("airsim_settings.json"):
        raise RuntimeError("Packaged AirSim settings differ from the release configuration")
    shutil.copyfile(CONFIG_DIR/"airsim_bright.json" if bright else packaged,settings)
    if bright:
        binary = exe.parent/("Blocks/Binaries/Win64/Blocks.exe" if os.name=="nt" else "Blocks/Binaries/Linux/Blocks")
        command=[str(binary),"-windowed","-ResX=640","-ResY=360","-nosound","-NoVSync","-unattended","-settings="+str(settings)]
    elif os.name=="nt":
        command=[os.environ["COMSPEC"],"/d","/c","call",exe.name]
    else:
        command=["bash",str(exe)]
    command += ["-abslog="+str(out/"unreal.log"),"-userdir="+str(out/"user")]
    commit_json(out/"launch.json",dict(launcher=str(exe),command=command,world_sha256=(exe.parent.parent/"archive.sha256").read_text(encoding="ascii")))
    with (out/"world_stdout.log").open("w") as log:
        proc=subprocess.Popen(command,cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT)
        c=None
        try:
            deadline=time.monotonic()+float(os.environ.get("EE535_RPC_STARTUP_SECONDS","600"))
            while time.monotonic()<deadline and proc.poll() is None:
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1",PORT))==0:break
                time.sleep(.5)
            else:raise RuntimeError("Blocks RPC startup failed. See "+str(out/"unreal.log"))
            a,c=connect(out)
            if json.loads(c.getSettingsString())!=read(settings):raise RuntimeError("Blocks loaded different vehicle settings.")
            scene=set(c.simListSceneObjects(".*"))
            missing = [o["name"] for o in config("map.json")["objects"] if o["name"] not in scene]
            if missing:raise RuntimeError(f"Mapped obstacles missing from Blocks: {missing}")
            if not bright:
                cam = c.simGetImages([a.ImageRequest("front_center",0,False,True),
                                      a.ImageRequest("stereo_right",0,False,True),
                                      a.ImageRequest("front_center",1,True,False)],**OPT)
                lidar = c.getLidarData(lidar_name="FrontLidar",**OPT)
                if len(cam)!=3 or any(x.width!=256 or x.height!=144 or not x.time_stamp for x in cam):
                    raise RuntimeError("Blocks camera geometry or timestamps differ from the experiment")
                if not lidar.time_stamp or len(lidar.point_cloud)<3:
                    raise RuntimeError("No timestamped XYZ return from FrontLidar")
                pose=c.simGetVehiclePose(**OPT)
                for i,channel in enumerate(("front_center","stereo_right")):
                    (out/(channel+".png")).write_bytes(cam[i].image_data_uint8)
                evidence=dict(settings_match=True,verified_obstacles=len(config("map.json")["objects"]),timestamps=[v.time_stamp for v in cam],
                              depth_values=len(cam[2].image_data_float),lidar_ns=lidar.time_stamp,lidar_points=len(lidar.point_cloud)//3,
                              initial_pose_m=pose.position.to_numpy_array().tolist(),pid=proc.pid)
                if os.name!="nt":
                    from pathlib import Path
                    executable=Path(f"/proc/{proc.pid}/exe").resolve()
                    if executable!=(exe.parent/"Blocks/Binaries/Linux/Blocks").resolve():raise RuntimeError(f"Unexpected server executable {executable}")
                    listener=subprocess.check_output(["ss","-ltnp","sport = :41471"],text=True)
                    if "pid="+str(proc.pid)+"," not in listener:raise RuntimeError("Linux process does not own the AirSim RPC port")
                    evidence.update(executable=str(executable),listener=listener)
                commit_json(out/"world_check.json",evidence)
            yield a,c,proc
        finally:
            if proc.poll() is None:
                if c is not None:
                    try:
                        c.simPause(False)
                        c.simRunConsoleCommand("quit")
                        proc.wait(30)
                    except Exception:
                        pass
                if proc.poll() is None:
                    if os.name=="nt":
                        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)
                    else:
                        proc.terminate()
                    proc.wait(timeout=30)

def launch(out,check=False):
    from deep_scene import measure
    from deep_capture import reset_for_takeoff
    with world(out) as (air,client,game):
        reset_for_takeoff(client)
        client.enableApiControl(True,**OPT);client.armDisarm(True,**OPT);client.takeoffAsync(**OPT).join()
        try:
            passed,_=measure(air,client,out/f"stationary_{time.time_ns()}",PRESETS["deep_night"],apply)
            if not passed:raise RuntimeError("Stationary lighting thresholds failed")
            if check:return
            print("RPC, cameras, LiDAR, mapped objects and day/night checks passed. Press Ctrl+C to stop Blocks.",flush=True)
            try:
                while game.poll() is None:time.sleep(.5)
            except KeyboardInterrupt:
                pass
        finally:
            if game.poll() is None:
                client.simPause(False)
                client.enableApiControl(False,**OPT)

def run(mode,out,route=None,light=None,speed=None):
    from training import train,collect
    from deep_capture import capture,FlightStartError,reset_for_takeoff
    import deep_scene
    from paper import models,details,summarize
    from tune_pf import FastMap
    custom=None
    if mode in ("train","full"):
        prepare_models(False)
        with world(DATA,bright=True):collect()
        custom=train()
        if mode=="train":return
    if mode!="full":prepare_models()
    out.mkdir(parents=True,exist_ok=True)
    if mode=="evaluate":out=ROOT/"outputs/reflight"
    routes=config("routes.json")
    names=list(config("flight_provenance.json"))
    if mode=="reflight":
        names=[n for n in names if (not route or n.split("_",1)[0]==route) and
               (not speed or n.rsplit("_",1)[1]==speed) and (not light or n.split("_",1)[1].rsplit("_",1)[0]==light)]
    if mode=="smoke":names=["R1_day_high","R1_deep_night_high"]
    if mode=="evaluate" and not all((out/"conditions"/n/"captured.json").is_file() for n in names):
        raise RuntimeError("evaluate requires completed outputs/reflight flight logs; run reflight first.")
    nets=None
    def evaluate_condition(name):
        nonlocal nets
        if nets is None:
            initial,selected=models(False),models(True,custom)
            epochs={m:read(DATA/m/"selection.json")["selected_epoch"] if custom else weights()[m]["selected"]["epoch"] for m in selected}
            nets=(initial,selected,FastMap(out/"native"),epochs)
        initial,selected,raymap,epochs=nets
        details(out/"conditions"/name,initial,selected,raymap,False,epochs)
    # A landed take can finish inference after an interruption with the renderer closed.
    pending=[]
    for name in names:
        if (out/"conditions"/name/"captured.json").is_file():
            evaluate_condition(name)
        else:
            pending.append(name)
    if pending:
        with world(out) as (a,c,_):
            reset_for_takeoff(c)
            c.enableApiControl(True,**OPT);c.armDisarm(True,**OPT);c.takeoffAsync(**OPT).join()
            try:
                passed,_=deep_scene.measure(a,c,out/f"pilot_{time.time_ns()}",PRESETS["deep_night"],apply)
                if not passed:raise RuntimeError("Stationary camera brightness gate failed; see pilot brightness.csv")
            finally:c.simPause(False);c.enableApiControl(False,**OPT)
            for name in pending:
                r,condition=name.split("_",1);light,speed=condition.rsplit("_",1)
                plan=config("commands/"+name+".json")
                if mode=="smoke":
                    plan["duration_ns"]=min(plan["duration_ns"],4_000_000_000)
                    plan["commands"]=[v for v in plan["commands"] if v["offset_ns"]<plan["duration_ns"]]
                route=dict(routes[r],light=light,speed_class=speed,recipe=plan,exposure_ns=plan["exposure_ns"])
                for attempt in range(3):
                    try:
                        capture(out,name,route,False,step_s=.018,scene_setup=lambda c,p:apply(c,PRESETS[light],p/"lighting.json"))
                        break
                    except FlightStartError as error:
                        print(f"{name} preflight attempt {attempt+1}: {error}",flush=True)
                        if attempt==2:raise
                # Score each completed flight before starting the next acquisition.
                c.simPause(True)
                c.simRunConsoleCommand("t.MaxFPS 5")
                try:
                    evaluate_condition(name)
                finally:
                    c.simRunConsoleCommand("t.MaxFPS 120")
                    c.simPause(False)
    summarize(out,names,False)
    from route_plot import plot
    plot(out,names)
    if len(names)==12 and mode in ('reflight','evaluate'):
        from manuscript import evaluate
        pilot=next((p.parent for p in sorted(out.glob('pilot_*/trial.json'),reverse=True) if read(p)['passed']),None)
        if pilot is None:raise RuntimeError('A complete fresh evaluation requires its stationary lighting pilot')
        evaluate(out,nets[2],nets[1],stationary_dir=pilot)

