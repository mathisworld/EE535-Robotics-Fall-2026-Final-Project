from collections import deque
import numpy as np
from PIL import Image
from bright_samples import speed_test
from paths import MAP
from blocks_map import rotation
from collect_depth_split import commit_json
from depth_pairs import save_rows
from event_depth import EventCamera, WINDOW, LINEAR
from f1_depth_pf import read, records, RayMap
from paths import SPEED
from split_baseline import ray_geometry


LUMA=np.array([.2126,.7152,.0722])

MAX_SCAN_AGE=60_000_000

def image(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))

def expose(history, t, duration):
    samples=[s for s in history if t-duration <= s[0] <= t]
    rel=np.array([s[0]-(t-duration) for s in samples],float)
    weights=np.diff(np.r_[0,(rel[:-1]+rel[1:])*.5,duration])/duration
    output=[]
    for side in [1,2]:
        value=sum(float(w)*LINEAR[s[side]] for w,s in zip(weights,samples))
        srgb=np.where(value<=.0031308,12.92*value,1.055*value**(1/2.4)-.055)
        output.append(np.rint(255*np.clip(srgb,0,1)).astype(np.uint8))
    return *output,len(samples)

def match(left,right,v,u):
    # Identical calibrated intrinsics and parallel optical axes. Search x_left - x_right.
    a,b=[(im[v-4:v+5]@LUMA).astype(np.float32) for im in (left,right)]
    def best(first,second,x,sign):
        radius=5
        patch=first[:,x-radius:x+radius+1]
        if patch.shape[1]!=11 or patch.std()<1.0:
            return np.nan
        shifted=x+sign*np.arange(42)
        ok=(shifted>=radius)&(shifted<first.shape[1]-radius)
        idx=shifted[ok,None]+np.arange(-radius,radius+1)
        costs=np.abs(second[:,idx]-patch[:,None,:]).mean(axis=(0,2))
        k=int(np.argmin(costs))
        if k==0 or k==len(costs)-1:
            return np.nan
        rivals=costs[np.abs(np.arange(len(costs))-k)>1]
        if rivals.min()<=1.08*costs[k]+.15:
            return np.nan
        denom=costs[k-1]+costs[k+1]-2*costs[k]
        return k+float(np.clip((costs[k-1]-costs[k+1])/(2*max(denom,1e-6)),-.5,.5))
    disp=[]
    for x in u:
        d=best(a,b,int(x),-1)
        reverse=best(b,a,int(round(x-d)),1) if np.isfinite(d) else np.nan
        disp.append(d if abs(d-reverse)<=1 else np.nan)
    return np.asarray(disp)

def lidar_ranges(cloud, bearings):
    horizontal=np.linalg.norm(cloud[:,:2],axis=1)
    el=np.rad2deg(np.arctan2(cloud[:,2],horizontal))
    az=np.rad2deg(np.arctan2(cloud[:,1],cloud[:,0]))
    values=[]
    for angle in bearings:
        keep=(np.abs(el)<.45)&(np.abs(az-angle)<=.8)&(horizontal>0)&np.isfinite(horizontal)
        values.append(float(np.median(horizontal[keep])) if keep.any() else np.nan)
    return values

def event_window_bounds(times, cutoffs):
    """Upper bounds directly on the packed timestamp field, without copying the stream."""
    cutoffs=np.asarray(cutoffs,dtype=np.int64)
    lower=np.zeros(cutoffs.shape,dtype=np.intp)
    upper=np.full(cutoffs.shape,len(times),dtype=np.intp)
    while True:
        active=lower<upper
        if not active.any():
            return lower
        mid=lower+(upper-lower)//2
        ids=np.nonzero(active)
        step_right=np.zeros_like(active)
        step_right[ids]=times[mid[ids]]<=cutoffs[ids]
        lower=np.where(step_right,mid+1,lower)
        upper=np.where(active & ~step_right,mid,upper)

def event_prefix_batch(events, cutoffs, prior_count, prior_on):
    """Cumulative counts through each cutoff that falls within this rendered frame."""
    offsets=event_window_bounds(events['t'],cutoffs)
    return [(prior_count+int(i),prior_on+int(np.count_nonzero(events['p'][:i]>0))) for i in offsets]

def prepare(root,pilot=False):
    if (root/"sensors.json").exists():
        return read(root/"sensors.json")
    captured=read(root/"captured.json")
    raw=root/captured["take"]
    frames=list(records(raw/"frames.jsonl"))
    t=np.array([f["rgb_ns"] for f in frames],dtype=np.int64)
    assert len(frames)==captured["frames"] and np.all(np.diff(t)>0)
    stamps=np.array([f["lidar_ns"] for f in frames],np.int64)
    assert np.all(np.diff(stamps)>=0)
    assert np.array_equal(np.r_[True,np.diff(stamps)>0],[f["lidar_new"] for f in frames])
    route=read(raw/"waypoints.json")
    duration=route["exposure_ns"]
    origin=captured["start_ns"]
    targets=np.searchsorted(t,np.arange(origin,t[-1]+1,WINDOW,dtype=np.int64))
    assert len(np.unique(targets))==len(targets)
    edges=np.column_stack((t[targets]-WINDOW,t[targets]))
    cutoffs,inverse=np.unique(edges.ravel(),return_inverse=True)
    prefixes=np.empty((len(cutoffs),2),dtype=np.int64)
    edge=0
    indices=set(targets)
    _,angles,u,v,factors=ray_geometry(raw)
    camera=read(raw/"camera.json")
    baseline=read(raw/"stereo.json")["baseline_m"]
    if pilot:
        refmap=RayMap(read(MAP)["objects"],80.)
    history=deque()
    sensor=EventCamera()
    event_count=on=0
    previous_scan=None
    pairs=[]
    raw_observations=[]
    checks=[]
    memory=[]
    for part in ("mono","stereo_right"):
        (root/part).mkdir(exist_ok=True)
    recent={}
    with (root/"events.bin").open("wb") as stream:
        for f in frames:
            i=f["i"]
            now=f["rgb_ns"]
            left=image(raw/f["rgb"])
            right=image(raw/f["right"])
            history.append((now,left,right))
            while now-history[0][0]>duration:
                history.popleft()
            ev=sensor.update(left,now)
            stream.write(ev.tobytes())
            stop=int(np.searchsorted(cutoffs,now,side='right'))
            if stop>edge:
                prefixes[edge:stop]=event_prefix_batch(ev,cutoffs[edge:stop],event_count,on)
                edge=stop
            on+=int(np.count_nonzero(ev["p"]==1))
            event_count+=len(ev)
            recent[f["lidar_ns"]]=f["lidar"]
            recent={s:p for s,p in recent.items() if s>=now-MAX_SCAN_AGE}
            if i not in indices:
                continue
            blurred,rb,count=expose(history,now,duration)
            k=len(pairs)
            for part,arr in [("mono",blurred),("stereo_right",rb)]:
                Image.fromarray(arr).save(root/part/f"{k:04}.png")
            if k==len(targets)//2:
                Image.fromarray(np.concatenate([np.concatenate([left,blurred],axis=1),np.concatenate([right,rb],axis=1)])).save(root/"sharp_blur.png")
            disp=match(blurred,rb,v,u)
            stereo=camera["fx"]*baseline/disp*factors
            eligible=[s for s in recent if s<=now]
            ns=max(eligible,default=None)
            reused=ns is not None and ns==previous_scan
            ranges=[np.nan]*7
            if ns is not None and not reused:
                ranges=lidar_ranges(np.load(raw/recent[ns]),angles)
                previous_scan=ns
            gt=np.load(raw/f["depth"])[v,u]*factors
            if pilot:
                p=f["vehicle"]
                rot=rotation(p["quat_xyzw"])
                state=np.r_[p["xyz_m"][:2],np.arctan2(rot[1,0],rot[0,0])][None]
                mapped=refmap.predict(state,np.deg2rad(angles),camera["translation_body_m"])[1][0]
                for j,a in enumerate(angles):
                    checks.append(dict(index=k,bearing_deg=a,u=u[j],v=v,map_m=mapped[j],gt_horizontal_m=gt[j],
                                       lidar_m=ranges[j],stereo_m=stereo[j],disparity_px=disp[j]))
            pairs.append(dict(index=k,source_frame=i,end_ns=now,gt_ns=f["depth_ns"],right_ns=f["right_ns"],
                            exposure_start_ns=now-duration,first_sharp_ns=history[0][0],sharp_frames=count,
                            distinct_left_images=len({hash(s[1].tobytes()) for s in history}),
                            distinct_right_images=len({hash(s[2].tobytes()) for s in history}),
                            blur_mean_abs_dn=float(np.abs(left.astype(np.int16)-blurred).mean()),
                            event_start_ns=now-WINDOW,gt_minus_rgb_end_ns=f["depth_ns"]-now,gt_minus_event_end_ns=f["depth_ns"]-now,
                            lidar_scan_ns=ns,lidar_age_ms=(now-ns)*1e-6 if ns is not None else "",lidar_reused=reused))
            raw_observations.append([disp,stereo,ranges,gt])
            memory.append(float(blurred.mean(axis=(0,1))@LUMA))
    assert edge==len(cutoffs) and len(pairs)==len(targets)
    for p,(start,end) in zip(pairs,prefixes[inverse].reshape(-1,2,2)):
        count,positive=end-start
        p.update(event_begin=int(start[0]),event_stop=int(end[0]),on=int(positive),off=int(count-positive))
    save_rows(root/"alignment.csv",pairs)
    np.save(root/"observations.npy",np.asarray(raw_observations))
    cmds=list(records(raw/"commands.jsonl"))
    speed=np.linalg.norm([f["gt_velocity_m_s"][:2] for f in frames],axis=1)
    ci=np.maximum(0,np.searchsorted([c["sim_ns"] for c in cmds],t,side="right")-1)
    moving=(t>=origin)&np.array([cmds[j]["phase"]=="translate" for j in ci])
    active_t=(t[-1]-t[0])*1e-9
    obs=np.asarray(raw_observations)
    stats=dict(frames=len(t),samples=len(pairs),events=event_count,on_per_s=on/active_t,off_per_s=(event_count-on)/active_t,
        dt_median_ms=float(np.median(np.diff(t))*1e-6),dt_max_ms=float(np.max(np.diff(t))*1e-6),
        mean_luma=float(np.mean(memory)),exposure_ms=duration*1e-6,shutter_min_frames=min(p["sharp_frames"] for p in pairs),
        shutter_max_frames=max(p["sharp_frames"] for p in pairs),new_scans=sum(f["lidar_new"] for f in frames),
        repeated_scan_skips=sum(p["lidar_reused"] for p in pairs),valid_stereo_windows=int(np.isfinite(obs[:,1,:]).any(axis=1).sum()),
        valid_lidar_windows=int(np.isfinite(obs[:,2,:]).any(axis=1).sum()),collisions=sum(f["new_collision"] for f in frames),
        **speed_test(t,speed,moving,SPEED[route["speed_class"]]))
    if pilot:
        save_rows(root/"geometry.csv",checks)
        for sensor in ("lidar","stereo"):
            # Only map-confirmed surfaces; keep every measured ray in the accompanying CSV.
            selected=[r for r in checks if 2<r["map_m"]<60 and abs(r["gt_horizontal_m"]-r["map_m"])<1 and np.isfinite(r[sensor+"_m"])]
            stats[sensor+"_map_checks"]=len(selected)
            if selected:
                stats[sensor+"_map_median_abs_m"]=float(np.median([abs(r[sensor+"_m"]-r["map_m"]) for r in selected]))
    commit_json(root/"sensors.json",stats)
    print(root.name,stats,flush=True)
    return stats
