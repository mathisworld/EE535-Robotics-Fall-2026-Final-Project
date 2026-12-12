from paths import OPT, CONFIG_DIR
from bright_capture import connect
from collect_depth_split import commit_json
from f1_depth_pf import read
import numpy as np
from blocks_map import rotation
from smoke import xyz, pose
import time, json


class FlightStartError(RuntimeError):
    """The simulator did not reach the pre-evaluation launch state."""

def reset_for_takeoff(client):
    client.simPause(False)
    client.reset()
    start=int(client.getMultirotorState(**OPT).timestamp)
    deadline=time.monotonic()+60
    while True:
        state=client.getMultirotorState(**OPT)
        elapsed=(int(state.timestamp)-start)*1e-9
        speed=float(np.linalg.norm(xyz(state.kinematics_estimated.linear_velocity)))
        # MultirotorApiBase::takeoff rejects estimated speeds above 0.05 m/s.
        if elapsed>=.6 and speed<=.05:
            return dict(sim_time_since_reset_s=elapsed,estimated_speed_m_s=speed)
        if time.monotonic()>=deadline:
            raise FlightStartError(f"Vehicle did not settle after reset: {elapsed:.3f} simulated seconds, {speed:.4f} m/s")
        time.sleep(.05)

def capture(run, name, route, pilot, *, scene_setup, step_s=.018):
    root = run/("pilot" if pilot else "conditions")/name
    root.mkdir(parents=True, exist_ok=True)
    if (root/"captured.json").exists():
        return
    path=root/f"take_{len(list(root.glob('take_*')))+1:02}"
    print(f"Starting {name} ({path.name})",flush=True)
    for part in ["left","right","depth","lidar"]:
        (path/part).mkdir(parents=True)
    a,c=connect(run)
    from msgpackrpc.error import RPCError
    assert json.loads(c.getSettingsString())==read(run/"airsim_settings.json")
    commit_json(path/"waypoints.json",route)
    commit_json(path/"sources.json",dict(left="simGetImages front_center Scene",right="simGetImages stereo_right Scene",
               gt_depth="simGetImages front_center DepthPlanar float metres",lidar="getLidarData FrontLidar SensorLocalFrame metres",
               gt="simGetVehiclePose and simGetGroundTruthKinematics paired with paused multirotor timestamp"))
    recipe=route['recipe']
    original=recipe['commands']
    duration=recipe['duration_ns']*1e-9
    ends=np.array([row['offset_ns']*1e-9 for row in original[1:]]+[duration])
    seq=[(row['phase'],row['vx_m_s'],row['vy_m_s'],row['yaw_deg'],row['duration_s']) for row in original]
    yaw=seq[0][3]
    start=route["xy"][0]
    try:
        commit_json(path/"preflight.json",reset_for_takeoff(c))
    except FlightStartError as error:
        commit_json(path/"failure.json",dict(error=repr(error)))
        raise
    scene_setup(c,path)
    c.enableApiControl(True,**OPT)
    armed=c.armDisarm(True,**OPT)
    phases=[]
    def phase(tag):
        st=c.getMultirotorState(**OPT)
        p=c.simGetVehiclePose(**OPT)
        phases.append(dict(phase=tag,sim_ns=int(st.timestamp),gt=pose(p.position,p.orientation)))
        commit_json(path/"phases.json",phases)
    try:
        phase("takeoff_start")
        try:
            lift=c.takeoffAsync(timeout_sec=15,**OPT).get() if armed else False
        except RPCError as error:
            phase("takeoff_rejected")
            commit_json(path/"takeoff_check.json",dict(armed=armed,rpc_error=str(error)))
            raise FlightStartError(f"Takeoff RPC rejected before evaluation: {error}") from error
        phase("takeoff_end")
        rise=phases[0]["gt"]["xyz_m"][2]-phases[-1]["gt"]["xyz_m"][2]
        commit_json(path/"takeoff_check.json",dict(armed=armed,takeoff_rpc=lift,rise_m=rise))
        if not armed or rise<.30:
            raise FlightStartError(f"Takeoff did not clear the ground: armed={armed}, RPC={lift}, rise={rise:.3f} m")
        phase("approach_start")
        c.simSetVehiclePose(a.Pose(a.Vector3r(*start,-2),a.to_quaternion(0,0,np.deg2rad(yaw))),True,**OPT)
        c.moveToPositionAsync(*start,-2,1,timeout_sec=12,yaw_mode=a.YawMode(False,yaw),**OPT).join()
        c.moveByVelocityZAsync(0,0,-2,1.5,yaw_mode=a.YawMode(False,yaw),**OPT).join()
        c.simPause(True)
        phase("approach_end")
        start_error=np.linalg.norm(np.array(phases[-1]["gt"]["xyz_m"])-[*start,-2])
        if start_error>=.8:
            raise FlightStartError(f"Approach error before measurement: {start_error:.3f} m")
        camera=read(CONFIG_DIR/"camera.json")
        req=[a.ImageRequest(n,0,False,True) for n in ("front_center","stereo_right")]+[a.ImageRequest("front_center",1,True,False)]
        c.simGetImages(req,**OPT)
        c.simContinueForTime(.04)
        im,ir,d=c.simGetImages(req,**OPT)
        body=c.simGetVehiclePose(**OPT)
        body_r=rotation(pose(body.position,body.orientation)["quat_xyzw"])
        mounts={}
        for image,n in [(im,"front_center"),(ir,"stereo_right")]:
            info=c.simGetCameraInfo(n,**OPT)
            pj=np.asarray(info.proj_mat.matrix)
            assert np.allclose(pj,camera["projection"],atol=1e-5)
            cam=pose(image.camera_position,image.camera_orientation)
            trans=body_r.T@(np.array(cam["xyz_m"])-xyz(body.position))
            rot=body_r.T@rotation(cam["quat_xyzw"])
            mounts[n]=dict(translation_body_m=trans.tolist(),camera_to_body_rotation=rot.tolist(),projection=pj.tolist(),
                           fx=float(128*pj[0,1]),fy=float(-72*pj[1,2]),cx=127.5,cy=71.5)
        delta=np.array(mounts["stereo_right"]["translation_body_m"])-mounts["front_center"]["translation_body_m"]
        assert np.allclose(delta,[0,.60,0],atol=.003) and np.allclose(mounts["front_center"]["translation_body_m"],[.46,0,0],atol=.012),mounts
        for m in mounts.values():
            assert np.allclose(m["camera_to_body_rotation"],np.eye(3),atol=.003)
        commit_json(path/"camera.json",dict(camera,**mounts["front_center"]))
        commit_json(path/"stereo.json",dict(cameras=mounts,baseline_m=float(np.linalg.norm(delta)),
                 rectification="parallel pinholes with identical projection and horizontal baseline; identity"))
        baseline=c.simGetCollisionInfo(**OPT).time_stamp
        origin=None
        i=0
        previous=-1
        next_progress=.25
        scan_ns=None
        t=c.getMultirotorState(**OPT).timestamp
        preroll=t
        with (path/"frames.jsonl").open("x") as frames,(path/"commands.jsonl").open("x") as cmds:
            while True:
                if origin is None and t-preroll>=100_000_000:
                    origin=t
                if origin is not None:
                    elapsed=(t-origin)*1e-9
                    if elapsed>=next_progress*ends[-1] and next_progress<1:
                        print(f"{name} {next_progress:.0%}: {i} frames, {elapsed:.1f} simulated seconds",flush=True)
                        next_progress+=.25
                    k=min(int(np.searchsorted(ends,elapsed,side="right")),len(seq)-1)
                    if previous!=k:
                        tag,vx,vy,heading,duration=seq[k]
                        c.moveByVelocityZAsync(float(vx),float(vy),-2,duration,yaw_mode=a.YawMode(False,float(heading)),**OPT)
                        cmds.write(json.dumps(dict(action="moveByVelocityZ",phase=tag,sim_ns=t,vx_m_s=vx,vy_m_s=vy,
                             yaw_deg=heading,z_m=-2,yaw_mode="absolute_deg",duration_s=duration))+"\n")
                        cmds.flush()
                        previous=k
                rpc=c.client.call_async
                pending=[rpc(key,"Drone1") for key in ("getMultirotorState","simGetVehiclePose","simGetGroundTruthKinematics","simGetCollisionInfo")]
                fl=rpc("getLidarData","FrontLidar","Drone1")
                fi=rpc("simGetImages",req,"Drone1",False)
                st,p,vel,hit=[cls.from_msgpack(f.get()) for cls,f in zip((a.MultirotorState,a.Pose,a.KinematicsState,a.CollisionInfo),pending)]
                scan=a.LidarData.from_msgpack(fl.get())
                im,ir,d=[a.ImageResponse.from_msgpack(v) for v in fi.get()]
                assert t==im.time_stamp==ir.time_stamp==d.time_stamp==st.timestamp
                assert all((j.width,j.height)==(256,144) and not j.message for j in (im,ir,d))
                rgb=f"left/{i:05}.png"
                right=f"right/{i:05}.png"
                depth=f"depth/{i:05}.npy"
                (path/rgb).write_bytes(im.image_data_uint8)
                (path/right).write_bytes(ir.image_data_uint8)
                np.save(path/depth,np.asarray(d.image_data_float,np.float32).reshape(144,256))
                fresh=scan_ns!=scan.time_stamp
                scan_ns=int(scan.time_stamp)
                scanfile=f"lidar/{scan_ns}.npy"
                if fresh:
                    np.save(path/scanfile,np.asarray(scan.point_cloud,np.float32).reshape(-1,3))
                row=dict(i=i,rgb=rgb,right=right,depth=depth,rgb_ns=t,right_ns=ir.time_stamp,depth_ns=d.time_stamp,
                         pose_ns=st.timestamp,vehicle=pose(p.position,p.orientation),camera=pose(d.camera_position,d.camera_orientation),
                         right_camera=pose(ir.camera_position,ir.camera_orientation),lidar_ns=scan_ns,lidar=scanfile,lidar_new=fresh,
                         lidar_pose=pose(scan.pose.position,scan.pose.orientation),gt_velocity_m_s=xyz(vel.linear_velocity),
                         phase=seq[previous][0] if origin is not None else "preroll",evaluate=origin is not None,
                         new_collision=hit.time_stamp>baseline,collision_ns=hit.time_stamp,collision_object=hit.object_name)
                frames.write(json.dumps(row)+"\n")
                if row["new_collision"]:
                    raise RuntimeError(f"Collision at {i}: {hit.object_name}")
                if origin is not None and (t-origin)*1e-9>=ends[-1]:
                    break
                for attempt in range(5):
                    c.simContinueForTime(step_s)
                    next_t=c.getMultirotorState(**OPT).timestamp
                    if next_t>t:
                        break
                    if next_t<t:
                        raise RuntimeError("Simulation clock moved backwards")
                    with (path/"clock_retries.jsonl").open("a") as log:
                        log.write(json.dumps(dict(frame=i,sim_ns=t,retry=attempt+1))+"\n")
                else:
                    raise RuntimeError("Simulation clock failed to advance after five steps")
                t=next_t
                i+=1
        phase("evaluation_end")
        c.simPause(False)
        c.moveByVelocityZAsync(0,0,-2,2.5,yaw_mode=a.YawMode(False,float(seq[-1][3])),**OPT).join()
        phase("landing_start")
        landed_rpc=c.landAsync(timeout_sec=22,**OPT).get()
        contact=c.simGetCollisionInfo(**OPT)
        if contact.time_stamp<phases[-1]["sim_ns"] and c.getMultirotorState(**OPT).landed_state!=a.LandedState.Landed:
            c.moveByVelocityAsync(0,0,.55,7,**OPT).join()
            landed_rpc=c.landAsync(timeout_sec=22,**OPT).get()
        phase("landing_end")
        st=c.getMultirotorState(**OPT)
        contact=c.simGetCollisionInfo(**OPT)
        commit_json(path/"landing.json",dict(command_completed=landed_rpc,landed_state=st.landed_state,
                    contact=contact.object_name,contact_ns=contact.time_stamp,velocity_m_s=xyz(st.kinematics_estimated.linear_velocity)))
        assert landed_rpc and (st.landed_state==a.LandedState.Landed or
            (contact.time_stamp>=phases[-2]["sim_ns"] and np.linalg.norm(xyz(st.kinematics_estimated.linear_velocity))<.15))
        c.armDisarm(False,**OPT)
        commit_json(root/"captured.json",dict(take=path.name,frames=i+1,start_ns=origin,end_ns=t))
        print("Captured",name,i+1,flush=True)
    except Exception as exc:
        commit_json(path/"failure.json",dict(error=repr(exc)))
        raise
    finally:
        c.simPause(False)
        c.enableApiControl(False,**OPT)
