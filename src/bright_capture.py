import json
import sys
import time
from types import SimpleNamespace
import numpy as np
from paths import PORT, ASSETS, CONFIG_DIR, airsim_root, config
from capture_event_f1 import preroll
from collect_depth_split import commit_json
from f1_depth_pf import read
from smoke import pose, xyz


def connect(run):
    codec=ASSETS/"rpc_codec"
    if codec.is_dir():
        sys.path.insert(0,str(codec.resolve()))
    sys.path.insert(0,str(airsim_root()/"PythonClient"))
    import airsim
    if codec.is_dir():
        import msgpack
        import msgpackrpc.transport.tcp as tcp
        if msgpack.version==(1,1,2):
            # Legacy AirSim RPC still passes the removed 'encoding' keyword.
            tcp.msgpack=SimpleNamespace(Packer=lambda encoding,default:msgpack.Packer(default=default,use_bin_type=True),
                                        Unpacker=lambda encoding:msgpack.Unpacker(raw=False,strict_map_key=False))
    c=airsim.MultirotorClient(port=PORT,timeout_value=45)
    deadline=time.monotonic()+60
    while True:
        responsive=c.ping()
        vehicles=c.listVehicles() if responsive else []
        marker=c.simListSceneObjects("OrangeBall") if "Drone1" in vehicles else []
        if responsive and "Drone1" in vehicles and marker:
            break
        if time.monotonic()>=deadline:
            c.client.close()
            raise RuntimeError(f"Blocks RPC opened before the required scene was ready: ping={responsive}, vehicles={vehicles}, OrangeBall={marker}")
        time.sleep(.25)
    c.client._transport._sockets[0]._stream.set_nodelay(True)
    assert json.loads(c.getSettingsString()).get("ApiServerPort")==PORT
    return airsim,c

def capture(run,r):
    base=run/"flights"/r["id"]
    base.mkdir(parents=True,exist_ok=True)
    marker=base/"captured.json"
    if marker.exists():
        return base/read(marker)["take"]
    path=base/f"take_{len(list(base.glob('take_*')))+1:02}"
    path.mkdir()
    for s in ("rgb","depth"):
        (path/s).mkdir()
    a,c=connect(run)
    opt=dict(vehicle_name="Drone1")
    c.simPause(False)
    c.reset()
    time.sleep(.7)
    c.enableApiControl(True,**opt)
    c.armDisarm(True,**opt)
    phases=[]
    def phase(label):
        st=c.getMultirotorState(**opt)
        p=c.simGetVehiclePose(**opt)
        phases.append(dict(phase=label,sim_ns=st.timestamp,gt=pose(p.position,p.orientation)))
        commit_json(path/"phases.json",phases)
    plan=config("training_commands.json")[r["id"]]
    seq=plan["commands"]
    yaw0=seq[0]["yaw_deg"]
    z=-2.
    start=r["xy"][0]
    req=[a.ImageRequest("front_center",a.ImageType.Scene,False,True),
         a.ImageRequest("front_center",a.ImageType.DepthPlanar,True,False)]
    step=plan["step_s"]
    try:
        phase("preflight")
        c.takeoffAsync(timeout_sec=15,**opt).join()
        # Simulator staging only, before any learning frames or motion increments.
        # The transfer from spawn can cross walls. Ignore sweep only during this staging teleport.
        # Normal vehicle collision detection remains active for the recorded flight.
        c.simSetVehiclePose(a.Pose(a.Vector3r(*start,z),a.to_quaternion(0,0,np.deg2rad(yaw0))),True,**opt)
        c.moveToPositionAsync(*start,z,1,timeout_sec=12,yaw_mode=a.YawMode(False,yaw0),**opt).join()
        c.moveByVelocityZAsync(0,0,z,1.5,yaw_mode=a.YawMode(False,yaw0),**opt).join()
        phase("stabilized")
        assert np.linalg.norm(np.subtract(phases[-1]["gt"]["xyz_m"],[*start,z]))<.8
        c.simPause(True)
        info=c.simGetCameraInfo("front_center",**opt)
        camera=read(CONFIG_DIR/"camera.json")
        assert np.allclose(info.proj_mat.matrix,camera["projection"],atol=1e-6)
        commit_json(path/"camera.json",camera)
        commit_json(path/"settings.json",json.loads(c.getSettingsString()))
        commit_json(path/"waypoints.json",r)
        preroll(path,c,req,opt,step)
        phase("recording_start")
        baseline=c.simGetCollisionInfo(**opt).time_stamp
        now=c.getMultirotorState(**opt).timestamp
        origin=now
        ends=np.array([s["offset_ns"] for s in seq[1:]]+[plan["end_offset_ns"]])*1.e-9
        previous=-1
        i=0
        with (path/"commands.jsonl").open("x") as commands,(path/"frames.jsonl").open("x") as frames:
            while True:
                elapsed=(now-origin)*1.e-9
                k=min(int(np.searchsorted(ends,elapsed,side="right")),len(seq)-1)
                if previous!=k:
                    row=seq[k]
                    tag,vx,vy,yaw,duration=(row[key] for key in ("phase","vx_m_s","vy_m_s","yaw_deg","duration_s"))
                    cmd=dict(action="moveByVelocityZ",phase=tag,sim_ns=int(now),host_ns=time.time_ns(),
                             vx_m_s=vx,vy_m_s=vy,z_m=z,yaw_mode="absolute_deg",yaw_deg=yaw,
                             duration_s=duration,planned_segment_s=row["planned_s"],world="NED")
                    c.moveByVelocityZAsync(float(vx),float(vy),z,duration,yaw_mode=a.YawMode(False,float(yaw)),**opt)
                    commands.write(json.dumps(cmd)+"\n")
                    commands.flush()
                    previous=k
                # These RPCs read the same paused physics state. Queue together to avoid serial round trips.
                rpc=c.client.call_async
                fs=rpc("getMultirotorState","Drone1")
                fp=rpc("simGetVehiclePose","Drone1")
                fv=rpc("simGetGroundTruthKinematics","Drone1")
                fh=rpc("simGetCollisionInfo","Drone1")
                fi=rpc("simGetImages",req,"Drone1",False)
                st=a.MultirotorState.from_msgpack(fs.get())
                p=a.Pose.from_msgpack(fp.get())
                vel=a.KinematicsState.from_msgpack(fv.get()).linear_velocity
                hit=a.CollisionInfo.from_msgpack(fh.get())
                im,d=[a.ImageResponse.from_msgpack(v) for v in fi.get()]
                t=int(im.time_stamp)
                assert t==d.time_stamp==st.timestamp and im.width==d.width==256 and im.height==d.height==144
                assert not im.message and not d.message
                rgb=f"rgb/{i:04}.png"
                dep=f"depth/{i:04}.npy"
                (path/rgb).write_bytes(im.image_data_uint8)
                np.save(path/dep,np.array(d.image_data_float,np.float32).reshape(144,256))
                col=dict(flag=hit.has_collided,ns=hit.time_stamp,name=hit.object_name)
                row=dict(i=i,rgb=rgb,depth=dep,rgb_ns=t,depth_ns=t,pose_ns=st.timestamp,host_ns=time.time_ns(),
                         vehicle=pose(p.position,p.orientation),camera=pose(d.camera_position,d.camera_orientation),
                         rgb_camera=pose(im.camera_position,im.camera_orientation),gt_velocity_m_s=xyz(vel),
                         collision=col,new_collision=hit.time_stamp>baseline)
                frames.write(json.dumps(row)+"\n")
                if row["new_collision"]:
                    raise RuntimeError(f"collision {r['id']} at {i}: {hit.object_name}")
                if (t-origin)*1.e-9>=ends[-1]:
                    break
                if i>4000 or (i>15 and t<=origin):
                    raise RuntimeError("simulation time not advancing")
                c.simContinueForTime(step)
                now=c.getMultirotorState(**opt).timestamp
                i+=1
        phase("recording_end")
    finally:
        c.simPause(False)
        c.hoverAsync(**opt).join()
        c.enableApiControl(False,**opt)
    commit_json(marker,dict(take=path.name,frames=i+1))
    print("Captured",r["id"],i+1,flush=True)
    return path
