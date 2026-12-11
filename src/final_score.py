import numpy as np
import torch
from blocks_map import rotation
from collect_depth_split import commit_json
from depth_pairs import csv_rows, save_rows
from event_depth import EVENT, voxel
from f1_depth_pf import read, records, CONFIG, run_filter, wrap
from final_sensors import image, prepare
from tune_pf import inputs


MODELS=["Monodepth2","E2DEPTH"]

METHODS=["Command","GT depth","LiDAR","Monodepth2","E2DEPTH","Stereo"]

SOURCES=["timestamped NED velocity and absolute yaw commands","AirSim front_center DepthPlanar float (m)",
         "AirSim getLidarData FrontLidar timestamped SensorLocalFrame XYZ (m)","blurred front_center RGB / Monodepth2",
         "sharp front_center / synthetic causal events / E2DEPTH","blurred front_center and stereo_right / measured disparity"]

def mono_input(path):
    return image(path).astype(np.float32).transpose(2,0,1).copy()/255

def infer(root,pairs,models, suffix="_depth.npy"):
    states={name:None for name in models}
    events=np.memmap(root/"events.bin",dtype=EVENT,mode="r") if (root/"events.bin").stat().st_size else np.empty(0,EVENT)
    out={name:np.lib.format.open_memmap(root/(name+suffix),mode="w+",dtype=np.float32,
                                       shape=(len(pairs),144,256)) for name in models}
    with torch.inference_mode():
        for k,p in enumerate(pairs):
            q=events[int(p["event_begin"]):int(p["event_stop"])]
            x={"E2DEPTH":voxel(q,int(p["end_ns"]),144,256),
               "Monodepth2":mono_input(root/"mono"/f"{k:04}.png")}
            for name,model in models.items():
                y,states[name]=model.forward(torch.from_numpy(x[name][None]).cuda(),states[name])
                out[name][k]=model.metric(y)[0,0].cpu().numpy()
    for v in out.values():
        v.flush()
    return out

def yaw(pose):
    r=rotation(pose["quat_xyzw"])
    return np.arctan2(r[1,0],r[0,0])

def truth(root,raw,frames):
    rows=[]
    def append(t,p,phase,evaluate):
        x,y,z=p["xyz_m"]
        a,b,c,d=p["quat_xyzw"]
        rows.append(dict(sensor_ns=t,x_m=x,y_m=y,z_m=z,qx=a,qy=b,qz=c,qw=d,yaw_deg=np.rad2deg(yaw(p)),
                         phase=phase,evaluation=int(evaluate)))
    for p in read(raw/"phases.json"):
        append(p["sim_ns"],p["gt"],p["phase"],False)
    for f in frames:
        append(f["pose_ns"],f["vehicle"],f["phase"],f["evaluate"])
    save_rows(root/"gt_trajectory.csv",sorted(rows,key=lambda r:r["sensor_ns"]))

def depth_score(root,pairs,models,gt,i):
    h=gt[:,i["v"],i["u"]]
    horizontal=h*i["factors"]
    good=np.isfinite(gt)&(gt>=2)&(gt<=80)
    common=good.copy()
    for d in models.values():
        common &= np.isfinite(d)&(d>0)
    stats=[]
    by_ray=[]
    for name,d in models.items():
        ok=good&np.isfinite(d)&(d>0)
        err=(d[ok]-gt[ok]).astype(np.float64)
        ce=(d[common]-gt[common]).astype(np.float64)
        pred=d[:,i["v"],i["u"]]*i["factors"]
        paired=np.isfinite(pred)&(pred>0)
        valid=np.isfinite(h)&(h>0)&(h<65504)
        far=valid&(horizontal>50)
        near=(pred<=50)&paired
        rays=valid&paired&(h>=2)&(h<=80)
        def avg(a): return float(np.mean(a)) if len(a) else ""
        for j,b in enumerate(CONFIG["nominal_bearings_deg"]):
            f=far[:,j]
            e=np.abs(pred[:,j]-horizontal[:,j])[rays[:,j]]
            by_ray.append(dict(model=name,bearing_deg=b,compared=len(e),horizontal_mae_m=avg(e),
                         false_near=int((f&near[:,j]).sum()),far_gt=int(f.sum()),valid_far_prediction=int((f&paired[:,j]).sum()),
                         false_near_rate=float((f&near[:,j]).sum()/f.sum()) if f.any() else ""))
        n=int(far.sum())
        stats.append(dict(model=name,gt_valid_pixels=int(good.sum()),compared_pixels=len(err),prediction_valid_rate=len(err)/good.sum(),
                     mae_m=avg(np.abs(err)),rmse_m=float(np.sqrt(np.mean(err**2))) if len(err) else "",
                     common_pixels=len(ce),common_mae_m=avg(np.abs(ce)),common_rmse_m=float(np.sqrt(np.mean(ce**2))) if len(ce) else "",
                     ray_compared=int(rays.sum()),ray_horizontal_mae_m=avg(np.abs((pred-horizontal)[rays])),
                     false_near=int((far&near).sum()),far_gt=n,false_near_rate=float((far&near).sum()/n) if n else ""))
    save_rows(root/"depth_metrics.csv",stats)
    save_rows(root/"rays.csv",by_ray)

def score(root,models,raymap,prepared=False):
    if (root/"scored.json").exists():
        return
    if not prepared:
        prepare(root)
    raw=root/read(root/"captured.json")["take"]
    pairs=csv_rows(root/"alignment.csv")
    route=read(raw/"waypoints.json")
    i=inputs(raw,pairs,route["xy"])
    depths=infer(root,pairs,models)
    ob=np.load(root/"observations.npy")
    sensor={"GT depth":ob[:,3],"LiDAR":ob[:,2],"Stereo":ob[:,1]}
    for name,d in depths.items():
        sensor[name]=d[:,i["v"],i["u"]]*i["factors"]
    sensor["E2DEPTH"][[int(p["event_begin"])==int(p["event_stop"]) for p in pairs]]=np.nan
    est={}
    counts={"Command":np.zeros(len(pairs),int)}
    for method in METHODS[1:]:
        ranges=sensor[method]
        observed=np.where((ranges<=CONFIG["max_range_m"])&(ranges>0)&np.isfinite(ranges),ranges,np.nan)
        mount=[.46,0,0] if method=="LiDAR" else i["mount"]
        bearings=i["bearings"]
        motion,est[method],diag,snap=run_filter(raymap,i["t"],observed,bearings,mount,i["initial"],i["steps"],CONFIG)
        est["Command"]=motion
        counts[method]=np.asarray([x[0] for x in diag])
        if method=="GT depth":
            np.savez_compressed(root/"gt_pf_particles.npz",**{str(k):np.column_stack(val) for k,val in snap.items()})
    # Read vehicle truth only after the estimators have completed.
    frames=list(records(raw/"frames.jsonl"))
    truth(root,raw,frames)
    sample=[frames[int(p["source_frame"])] for p in pairs]
    gt=np.array([[*f["vehicle"]["xyz_m"][:2],yaw(f["vehicle"])] for f in sample])
    results=[]
    for method,source in zip(METHODS,SOURCES):
        state=est[method]
        error=np.linalg.norm(state[:,:2]-gt[:,:2],axis=1)
        yawerr=np.rad2deg(wrap(state[:,2]-gt[:,2]))
        count=counts[method]
        rows=[dict(sensor_ns=int(t),x_m=x,y_m=y,yaw_deg=np.rad2deg(wrap(a)),gt_x_m=g[0],gt_y_m=g[1],gt_yaw_deg=np.rad2deg(g[2]),
                   planar_error_m=e,yaw_error_deg=ye,valid_rays=int(n)) for t,(x,y,a),g,e,ye,n in zip(i["t"],state,gt,error,yawerr,count)]
        save_rows(root/(method.replace(" ","_")+"_trajectory.csv"),rows)
        results.append(dict(method=method,source=source,planar_rmse_m=float(np.sqrt(np.mean(error**2))),final_error_m=float(error[-1]),
                 yaw_rmse_deg=float(np.sqrt(np.mean(yawerr**2))),score_times=len(count),observed_times=int((count>0).sum()),
                 valid_observation_rate=float((count>0).mean()) if method!="Command" else "",
                 missing_observation_rate=float((count==0).mean()) if method!="Command" else ""))
    save_rows(root/"location_metrics.csv",results)
    depth_gt=np.stack([np.load(raw/f["depth"]) for f in sample])
    depth_score(root,pairs,depths,depth_gt,i)
    from final_plots import flight_figures
    flight_figures(root,raw,pairs,depths,depth_gt,sample,est,gt,i)
    commit_json(root/"scored.json",dict(samples=len(pairs),methods=len(results),depth_models=len(depths)))
    print("Scored",root.name,flush=True)
