import os
import numpy as np
from PIL import Image
from paths import MAP
from collect_depth_split import commit_json
from depth_pairs import csv_rows, mask, preview, save_rows
from event_depth import EVENT, EventCamera, WINDOW, voxel
from f1_depth_pf import read, records
from blocks_map import rotation
from split_baseline import ray_geometry


def motion_inputs(commands,times,initial_yaw):
    """Integrate only time-stamped NED velocity and absolute yaw commands."""
    times=np.asarray(times,dtype=np.int64)
    cmds=[c for c in commands if c["action"]=="moveByVelocityZ"]
    start=np.array([c["sim_ns"] for c in cmds],np.int64)
    yaw_changes=np.zeros(len(times))
    xy=np.zeros((len(times),2))
    last=initial_yaw
    for i,c in enumerate(cmds):
        stop=start[i]+round(c["duration_s"]*1.e9)
        if i+1<len(cmds):
            stop=min(stop,start[i+1])
        seconds=np.clip(times-start[i],0,max(0,stop-start[i]))*1.e-9
        xy+=seconds[:,None]*[c["vx_m_s"],c["vy_m_s"]]
        delta=(c["yaw_deg"]-last+180)%360-180
        yaw_changes[times>=start[i]]+=delta
        last=c["yaw_deg"]
    return xy,yaw_changes

def speed_test(t,speed,active,target):
    dt=np.diff(t)*1.e-9
    inside=active[:-1]&(np.abs(speed[:-1]-target)<=.15*target)
    running=longest=0.
    for ok,d in zip(inside,dt):
        running=running+d if ok else 0.
        longest=max(longest,running)
    return dict(command_m_s=target,actual_p95_m_s=float(np.percentile(speed[active],95)),
                actual_peak_m_s=float(speed[active].max()),within_15pct_s=float(dt[inside].sum()),
                longest_hold_s=float(longest))

def analyze_motion(raw,r,where):
    frames=list(records(raw/"frames.jsonl"))
    cmds=[c for c in records(raw/"commands.jsonl") if c["action"]=="moveByVelocityZ"]
    t=np.array([f["rgb_ns"] for f in frames],np.int64)
    v=np.array([f["gt_velocity_m_s"][:2] for f in frames])
    speed=np.linalg.norm(v,axis=1)
    xy=np.array([f["vehicle"]["xyz_m"][:2] for f in frames])
    actual=np.rad2deg(np.unwrap([np.arctan2(rotation(f["vehicle"]["quat_xyzw"])[1,0],
                                             rotation(f["vehicle"]["quat_xyzw"])[0,0]) for f in frames]))
    start_yaw=cmds[0]["yaw_deg"]
    pred_xy,yaw=motion_inputs(cmds,t,start_yaw)
    start=np.array([c["sim_ns"] for c in cmds],dtype=np.int64)
    index=np.maximum(0,np.searchsorted(start,t,side="right")-1)
    cmdspeed=np.array([np.hypot(c["vx_m_s"],c["vy_m_s"]) for c in cmds])[index]
    speeds=[speed_test(t,speed,np.isclose(cmdspeed,target),target) for target in np.unique(cmdspeed.round(6)) if target>.1]
    durations=(t[-1]-t[0])*1.e-9
    rows=[dict(sensor_ns=int(ti),command_dx_m=x,command_dy_m=y,command_net_yaw_deg=ang,
          gt_net_yaw_deg=act-actual[0],command_speed_m_s=cv,actual_speed_m_s=av)
          for ti,(x,y),ang,act,cv,av in zip(t,pred_xy,yaw,actual,cmdspeed,speed)]
    save_rows(where/"motion_replay.csv",rows)
    length=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
    return dict(speeds=speeds,duration_s=float(durations),distance_m=length,mean_speed_m_s=length/durations,
                cmd_net_yaw_deg=float(yaw[-1]),actual_net_yaw_deg=float(actual[-1]-actual[0]),
                actual_abs_turn_deg=float(np.abs(np.diff(actual)).sum()),cmd_abs_turn_deg=float(np.abs(np.diff(yaw)).sum()),
                yaw_tracking_rmse_deg=float(np.mean(((actual-actual[0])-yaw)**2)**.5),
                start_error_m=float(np.linalg.norm(xy[0]-r["xy"][0])),end_error_m=float(np.linalg.norm(xy[-1]-r["xy"][-1])))

def synthesize(raw,folder,frames):
    temp=folder/"event_stream.tmp"
    sensor=EventCamera()
    num=0
    with temp.open("wb") as f:
        for r in list(records(raw/"preroll/frames.jsonl"))+frames:
            t=r["rgb_ns"]
            if sensor.previous is not None and sensor.time==t:
                continue
            with Image.open(raw/r["rgb"]) as im:
                ev=sensor.update(np.asarray(im.convert("RGB")),t)
            f.write(ev.tobytes())
            num+=len(ev)
    src=np.memmap(temp,dtype=EVENT,mode="r",shape=(num,))
    target=folder/"events.npy"
    dest=np.lib.format.open_memmap(target,mode="w+",dtype=EVENT,shape=(num,))
    for offset in range(0,num,250000):
        dest[offset:offset+250000]=src[offset:offset+250000]
    del dest,src
    temp.unlink()
    return target

def prepare(run,r,raw):
    folder=run/"common"/r["id"]
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"ready.json").exists():
        return read(folder/"ready.json")
    frames=list(records(raw/"frames.jsonl"))
    t=np.array([f["rgb_ns"] for f in frames],np.int64)
    assert len(t)>1 and np.all(np.diff(t)>=0)
    for f in frames:
        assert f["rgb_ns"]==f["depth_ns"]==f.get("pose_ns",f.get("before_ns")) and not f["new_collision"]
    existing="existing" in r
    evpath=raw/"events.npy" if existing else synthesize(raw,folder,frames)
    stream=np.load(evpath,mmap_mode="r")
    ts=stream["t"].copy()
    assert np.all(np.diff(ts)>=0)
    if existing:
        old=csv_rows(raw/"pairs.csv")
        match=[(int(a["end_ns"]),int(a["source_frame"])) for a in old]
    else:
        ends=np.arange(t[0]+WINDOW,t[-1]+1,WINDOW,dtype=np.int64)
        match=list(zip(ends,np.searchsorted(t,ends)))
    nominal,bearings,u,v,factor=ray_geometry(raw)
    pairs=[]
    light=[]
    valid_rays=[]
    for k,(nom,i) in enumerate(match):
        f=frames[i]
        end=int(t[i])
        start=end-WINDOW
        a,b=np.searchsorted(ts,[start,end],side="right")
        q=stream[a:b]
        assert len(q)==0 or (start<q["t"][0]<=q["t"][-1]<=end)
        g=np.load(raw/f["depth"])
        with Image.open(raw/f["rgb"]) as im:
            rgb=np.asarray(im.convert("RGB"))
        assert g.dtype==np.float32 and g.shape==rgb.shape[:2]==(144,256)
        good=int(mask(g).sum())
        assert good>0
        valid_rays.append(g[v,u]*factor)
        light.append(float(rgb.mean(axis=(0,1))@[.2126,.7152,.0722]))
        on=int((q["p"]>0).sum())
        pairs.append(dict(index=k,start_ns=start,end_ns=end,rgb_ns=end,gt_ns=int(f["depth_ns"]),delta_ns=0,
                          nominal_end_ns=int(nom),nominal_lag_ns=end-int(nom),source_frame=int(i),
                          rgb=f["rgb"],gt=f["depth"],event_begin=int(a),event_stop=int(b),
                          on=on,off=len(q)-on,valid_pixels=good))
    assert all(a["end_ns"]<b["end_ns"] for a,b in zip(pairs,pairs[1:]))
    save_rows(folder/"pairs.csv",pairs)
    k=len(pairs)//2
    demo=dict(pairs[k],gt=str((raw/pairs[k]["gt"]).resolve()),rgb=str((raw/pairs[k]["rgb"]).resolve()))
    preview(folder,demo,stream,r["id"])
    sample=pairs[k]
    check=voxel(stream[sample["event_begin"]:sample["event_stop"]],sample["end_ns"],144,256)
    assert check.shape==(5,144,256) and np.isfinite(check).all()
    motion=analyze_motion(raw,r,folder)
    positions=np.array(valid_rays)
    lag=[a["nominal_lag_ns"]*1e-6 for a in pairs]
    light_cfg=read(MAP.parent/"level_lighting.json")
    photo=dict(level=light_cfg,light_class="bright",rgb_luma="Rec.709 weighted 8-bit RGB, all common frames",
               luma_mean=float(np.mean(light)),luma_p10=float(np.percentile(light,10)),luma_p90=float(np.percentile(light,90)),
               motion_blur=("original AirSim front camera inherited defaults; no explicit amount saved" if existing else
                            "r.MotionBlurQuality=0 (launch log), no camera amount override"),
               exposure="level bias +1, min/max 1; no front camera settings override; physical shutter duration unavailable")
    commit_json(folder/"photometry.json",photo)
    result=dict(id=r["id"],split=r["split"],shape=r["shape"],speed_class=r["speed_class"],
                raw_relative=os.path.relpath(raw,run),events_relative=os.path.relpath(evpath,run),
                pairs_relative=os.path.relpath(folder/"pairs.csv",run),reuse=existing,
                lighting="bright",luma_mean=photo["luma_mean"],pairs=len(pairs),frames=len(frames),events=len(stream),
                on=sum(q["on"] for q in pairs),off=sum(q["off"] for q in pairs),collision=False,
                rgb_gt_max_ns=0,event_end_gt_max_ns=0,nominal_lag_max_ms=max(lag),nominal_lag_median_ms=float(np.median(lag)),
                capture_dt_median_ms=float(np.median(np.diff(t))*1.e-6),capture_dt_max_ms=float(np.max(np.diff(t))*1.e-6),
                any_ray_gt50_windows=int((positions>50).any(axis=1).sum()),
                side_le10_windows=int((positions[:,[0,1,5,6]]<=10).any(axis=1).sum()),
                front_range_p10_m=float(np.percentile(positions[:,3],10)),front_range_p90_m=float(np.percentile(positions[:,3],90)),
                **motion)
    commit_json(folder/"ready.json",result)
    return result
