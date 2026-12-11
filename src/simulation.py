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
    deadline=time.monotonic()+5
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
    shutil.copyfile(CONFIG_DIR/("airsim_bright.json" if bright else "airsim_settings.json"),settings)
    with (out/"world_stdout.log").open("w") as log:
        proc=subprocess.Popen([str(exe),"-windowed","-ResX=384","-ResY=216","-nosound","-NoVSync","-unattended",
            "-settings="+str(settings),"-ExecCmds=t.IdleWhenNotForeground 0,t.MaxFPS 120,r.MotionBlurQuality 0","-abslog="+str(out/"unreal.log")],cwd=exe.parent,stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+150
            while time.monotonic()<deadline and proc.poll() is None:
                with socket.socket() as s:
                    if s.connect_ex(("127.0.0.1",PORT))==0:break
                time.sleep(.5)
            else:raise RuntimeError("Blocks RPC startup failed. See "+str(out/"unreal.log"))
            a,c=connect(out)
            if json.loads(c.getSettingsString())!=read(settings):raise RuntimeError("Blocks loaded different vehicle settings.")
            missing = [o["name"] for o in config("map.json")["objects"] if not c.simListSceneObjects("^"+o["name"]+"$")]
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
            yield a,c
        finally:
            if proc.poll() is None:
                try:connect(out)[1].simRunConsoleCommand("quit");proc.wait(15)
                except Exception:proc.terminate();proc.wait()

def launch(out):
    from deep_scene import measure
    with world(out) as (air,client):
        client.enableApiControl(True,**OPT)
        try:
            passed,_=measure(air,client,out/f"stationary_{time.time_ns()}",PRESETS["deep_night"],apply)
            if not passed:raise RuntimeError("Stationary lighting thresholds failed")
            print("RPC, cameras, LiDAR, mapped objects and day/night checks passed. Press Ctrl+C to stop Blocks.",flush=True)
            while True:time.sleep(1)
        finally:
            client.simPause(False)
            client.enableApiControl(False,**OPT)

def run(mode,out):
    if mode!="evaluate":package()
    from training import train,collect
    from deep_capture import capture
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
    if mode=="smoke":names=["R1_day_high","R1_deep_night_high"]
    if mode!="evaluate":
        with world(out) as (a,c):
            c.simPause(False);c.reset();c.enableApiControl(True,**OPT);c.armDisarm(True,**OPT);c.takeoffAsync(**OPT).join()
            try:
                passed,_=deep_scene.measure(a,c,out/f"pilot_{time.time_ns()}",PRESETS["deep_night"],apply)
                if not passed:raise RuntimeError("Stationary camera brightness gate failed; see pilot brightness.csv")
            finally:c.simPause(False);c.enableApiControl(False,**OPT)
            for name in names:
                r,condition=name.split("_",1);light,speed=condition.rsplit("_",1)
                plan=config("commands/"+name+".json")
                if mode=="smoke":
                    plan["duration_ns"]=min(plan["duration_ns"],4_000_000_000)
                    plan["commands"]=[v for v in plan["commands"] if v["offset_ns"]<plan["duration_ns"]]
                route=dict(routes[r],light=light,speed_class=speed,recipe=plan,exposure_ns=plan["exposure_ns"])
                capture(out,name,route,False,step_s=.018,scene_setup=lambda c,p:apply(c,PRESETS[light],p/"lighting.json"))
    if mode=="evaluate" and not all((out/"conditions"/n/"captured.json").is_file() for n in names):
        raise RuntimeError("evaluate requires completed outputs/reflight flight logs; run reflight first.")
    init,sel=models(False),models(True,custom)
    epochs={m:read(DATA/m/"selection.json")["selected_epoch"] if custom else weights()[m]["selected"]["epoch"] for m in sel}
    raymap=FastMap(out/"native")
    for n in names:details(out/"conditions"/n,init,sel,raymap,False,epochs)
    summarize(out,names,False)
    from route_plot import plot
    plot(out,names)

