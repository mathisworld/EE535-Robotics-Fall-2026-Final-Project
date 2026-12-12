"""Recompute the printed tables and route diagnostics from inference and flight clocks."""
from pathlib import Path
import numpy as np
from depth_pairs import csv_rows, save_rows
from f1_depth_pf import CONFIG, read, records, run_filter
from paths import ROOT, config
from tune_pf import inputs


def r3_replay(out, raymap):
    folder = out/"conditions/R3_deep_night_high"
    pairs = csv_rows(folder/"alignment.csv")
    raw = folder/read(folder/"captured.json")["take"]
    motion = inputs(raw, pairs, read(raw/"waypoints.json")["xy"])
    unfiltered = {}
    observed = {}
    for label, model in [("RGB", "Monodepth2"), ("Event", "E2DEPTH")]:
        depth = np.load(folder/(model+"_depth.npy"), mmap_mode="r")
        ranges = depth[:, motion["v"], motion["u"]] * motion["factors"]
        unfiltered[label] = ranges
        observed[label] = np.where((ranges > 0) & (ranges <= CONFIG["max_range_m"]), ranges, np.nan)
    empty = [int(p["event_begin"]) == int(p["event_stop"]) for p in pairs]
    observed["Event"][empty] = np.nan
    gt = np.array([[float(r["gt_x_m"]), float(r["gt_y_m"]), np.deg2rad(float(r["gt_yaw_deg"]))]
                   for r in csv_rows(folder/"Command_trajectory.csv")])
    split = 151
    _, mapped = raymap.predict(gt[:split], motion["bearings"], motion["mount"])
    hits = np.isfinite(mapped)
    checks = []
    for name, ranges in unfiltered.items():
        residual = abs(ranges[:split] - mapped)
        checks.append((name, "map_residual_median_m", np.nanmedian(residual[hits])))
    checks.append(("Map", "early_hits", int(hits.sum())))
    rows = []
    for first in observed:
        for last in observed:
            ranges = np.concatenate((observed[first][:split], observed[last][split:]))
            _, state, _, _ = run_filter(raymap, motion["t"], ranges, motion["bearings"],
                                        motion["mount"], motion["initial"], motion["steps"], CONFIG)
            squared = ((state[:, :2] - gt[:, :2])**2).sum(axis=1)
            rows.append(dict(model=first+"-"+last, first_samples=split, remaining_samples=len(gt)-split,
                             planar_rmse_m=np.sqrt(squared.mean()), first_rmse_m=np.sqrt(squared[:split].mean()),
                             remaining_rmse_m=np.sqrt(squared[split:].mean())))
    save_rows(out/"r3_switch.csv", rows)
    return rows, checks


def r2_bins(out):
    folder = out/"conditions/R2_deep_night_high"
    raw = folder/read(folder/"captured.json")["take"]
    frames = list(records(raw/"frames.jsonl"))
    pairs = csv_rows(folder/"alignment.csv")
    arrays = {model+"_"+label: np.load(folder/(model+suffix), mmap_mode="r")
              for model in ["E2DEPTH", "Monodepth2"]
              for label, suffix in [("0", "_epoch0.npy"), ("selected", "_depth.npy")]}
    sums = {}
    for k, pair in enumerate(pairs):
        gt = np.load(raw/frames[int(pair["source_frame"])]["depth"]).astype(np.float64)
        valid = np.isfinite(gt) & (gt >= 2) & (gt <= 80)
        for a in arrays.values():
            valid &= np.isfinite(a[k]) & (a[k] > 0)
        for lo, hi in [(2,20),(20,50),(50,80)]:
            mask = valid & (gt >= lo) & ((gt <= hi) if hi == 80 else (gt < hi))
            for name, a in arrays.items():
                d = a[k][mask]-gt[mask]
                acc = sums.setdefault((name,lo,hi), np.zeros(3))
                acc += [d.size, d.sum(), np.square(d).sum()]
    rows = [dict(model=name, min_m=lo, max_m=hi, pixels=int(n), bias_m=s/n, rmse_m=np.sqrt(sq/n))
            for (name,lo,hi),(n,s,sq) in sums.items()]
    save_rows(out/"r2_distance_bins.csv", rows)
    return rows


def evaluate(out, raymap, models, stationary_dir=None):
    depth = csv_rows(out/"depth_four_state_summary.csv")
    positions = csv_rows(out/"location_summary.csv") + csv_rows(out/"location_72.csv")
    switches, early = r3_replay(out,raymap)
    bins = r2_bins(out)
    results = []
    def compare(experiment, model, route, light, speed, metric, paper_value, actual):
        ref = float(paper_value)
        digits = len(str(paper_value).partition(".")[2])
        delta = abs(float(actual)-ref)
        status="MEASURED" if stationary_dir else ("PASS" if format(float(actual),f".{digits}f")==format(ref,f".{digits}f") else "FAIL")
        results.append(dict(experiment=experiment, model=model, route=route, light=light, speed=speed,
                            metric=metric, paper_value=paper_value, reproduced_value=actual, absolute_error=delta,
                            relative_error=(delta/abs(ref) if ref else ""), printed_decimals=digits,
                            status=status))
    for r in csv_rows(ROOT/"reference_results/manuscript_cells.csv"):
        model, route, light, speed = (r[k] for k in ("model","route","light","speed"))
        if r["experiment"]=="III":
            actual=next(x["mean_route_common_rmse_m"] for x in depth if
                        x["model"]+"_"+x["epoch"]==model and (x["light"],x["speed"])==(light,speed))
        elif r["experiment"]=="IV":
            x=next(x for x in positions if x.get("route","Mean")==route and x["method"]==model and
                   (x["light"],x["speed"])==(light,speed))
            actual=x.get("planar_rmse_m",x.get("mean_route_planar_rmse_m"))
        else:
            actual=next(x["planar_rmse_m"] for x in switches if x["model"]==model)
        compare(**r,actual=actual)
    for model,lo,metric,published in [
        ("E2DEPTH_selected",2,"bias_m","15.84"),("Monodepth2_selected",2,"bias_m","-1.47"),
        ("E2DEPTH_selected",2,"rmse_m","23.81"),("Monodepth2_selected",2,"rmse_m","3.14"),
        ("E2DEPTH_selected",20,"rmse_m","14.61"),("Monodepth2_selected",20,"rmse_m","18.78"),
        ("E2DEPTH_selected",50,"rmse_m","32.51"),("Monodepth2_selected",50,"rmse_m","42.73"),
        ("E2DEPTH_0",2,"rmse_m","9.27")]:
        actual=next(x[metric] for x in bins if x["model"]==model and x["min_m"]==lo)
        compare("IV-C text",model,"R2","deep_night","high",str(lo)+"m_bin_"+metric,published,actual)
    for model,metric,published in [("RGB","map_residual_median_m","1.33"),("Event","map_residual_median_m","2.14"),
                                   ("Map","early_hits","439")]:
        compare("IV-D text",model,"R3","deep_night","high",metric,published,
                next(v for m,k,v in early if k==metric and model==m))
    for model,metric,pub in [("RGB-RGB","first_rmse_m","1.64"),("Event-Event","first_rmse_m","2.95"),
                             ("RGB-Event","remaining_rmse_m","3.41"),("Event-Event","remaining_rmse_m","4.25")]:
        compare("IV-D text",model,"R3","deep_night","high",metric,pub,next(r[metric] for r in switches if r["model"]==model))
    scores = csv_rows(out/"depth_four_state_48.csv")
    for route,model,metric,pub in [
        ("R2","E2DEPTH","common_rmse_m","22.88"),("R2","Monodepth2","common_rmse_m","14.96"),
        ("R2","E2DEPTH","ray_horizontal_mae_m","17.96"),("R2","Monodepth2","ray_horizontal_mae_m","25.34"),
        ("R3","E2DEPTH","ray_horizontal_mae_m","13.33"),("R3","Monodepth2","ray_horizontal_mae_m","18.25"),
        ("R2","Monodepth2","far_gt","2632"),("R2","Monodepth2","false_near","2588"),("R2","E2DEPTH","false_near","1699"),
        ("R2","E2DEPTH","score_times","537"),("R2","E2DEPTH","empty_event_windows","0")]:
        x=next(x for x in scores if x["route"]==route and x["model"]==model and int(x["epoch"]) and x["light"]=="deep_night" and x["speed"]=="high")
        compare("IV-C/D text",model,route,"deep_night","high",metric,pub,x[metric])
    for split,n,num in [("train",30,6576),("validation",6,1416),("day",6,5312),("deep_night",6,5312)]:
        if split in ("train","validation"):
            counts=[int(r["pairs"]) for r in csv_rows(ROOT/"config/collection_counts.csv") if r["id"].startswith("T" if split=="train" else "V")]
        else:
            counts=[int(r["score_times"]) for r in scores if r["light"]==split and r["model"]=="E2DEPTH" and r["epoch"]=="0"]
        for metric,ref,value in [("flights",n,len(counts)),("pairs",num,sum(counts))]:
            compare("II","dataset",split,"day" if split in ("train","validation") else split,"all",metric,str(ref),value)
    from sensor_table import measure
    for name,metric,pub,actual in measure(out,stationary_dir):
        compare("I",name,"all","both","both",metric,pub,actual)
    for route,length in [("R1","55.2"),("R2","72.1"),("R3","59.1")]:
        points=np.array(config("routes.json")[route]["xy"])
        compare("IV-A", "planned flight",route,"both","both","length_m",length,np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
    speeds=[]
    for name in config("flight_provenance.json"):
        if stationary_dir:
            flight=out/"conditions"/name
            raw=flight/read(flight/"captured.json")["take"]
            velocity=np.array([r["gt_velocity_m_s"][:2] for r in records(raw/"frames.jsonl") if r["evaluate"]])
        else:
            with np.load(ROOT/"config/flight_speeds"/(name+".npz")) as archive:
                velocity=archive["velocity_ne_m_s"]
        speeds.append(dict(condition=name,samples=len(velocity),median_m_s=np.median(np.linalg.norm(velocity,axis=1))))
    save_rows(out/"flight_speed_medians.csv",speeds)
    high=[row["median_m_s"] for row in speeds if row["condition"].endswith("_high")]
    for label,pub,value in [("minimum","2.79",min(high)),("maximum","2.85",max(high))]:
        compare("IV-A","measured velocity","all","both","high",label+"_route_median_m_s",pub,value)
    for row in speeds:
        if row["condition"].endswith("_low"):
            compare("IV-A","measured velocity",row["condition"],"fresh" if stationary_dir else "recorded","low","approx_median_m_s","0.99",row["median_m_s"])
    counts=csv_rows(ROOT/"config/collection_counts.csv")
    for split,expected in [("train",[14,8,8]),("val",[3,2,1])]:
        for shape,n in zip(["straight","L","bypass"],expected):
            compare("III/IV-B","dataset",split,"day","all",shape+"_flights",str(n),
                    sum(row["split"]==split and row["shape"]==shape for row in counts))
    for name,pub in [("Monodepth2","14329236"),("E2DEPTH","10710401")]:
        compare("III-A",name,"all","day","both","network_parameters",pub,sum(p.numel() for p in models[name].net.parameters()))
    light_rows=csv_rows(out/"static_lighting_measurements.csv")
    for light,region,lo,hi in [("day","sky","205","211"),("day","ground","180","192"),("day","surface","94","101"),
                               ("deep_night","sky","12","12"),("deep_night","ground","11","14"),("deep_night","surface","1.6","1.6")]:
        medians=[float(x["median"]) for x in light_rows if (x["light"],x["region"])==(light,region)]
        for label,pub,value in [("min",lo,min(medians)),("max",hi,max(medians))]:
            compare("IV-A","stationary RGB","two views",light,"stationary",region+"_"+label+"_median_DN",pub,value)
    pixels=[r for r in bins if r["model"]=="E2DEPTH_selected"]
    compare("IV-C text","common depth mask","R2","deep_night","high","near_percent","70",
            100*sum(r["pixels"] for r in pixels if r["min_m"]==2)/sum(r["pixels"] for r in pixels))
    mean={x["method"]:float(x["mean_route_planar_rmse_m"]) for x in positions if "mean_route_planar_rmse_m" in x and x["light"]=="deep_night" and x["speed"]=="high"}
    compare("IV-D text","RGB minus events","Mean","deep_night","high","mean_pf_difference_m","0.028",mean["Monodepth2"]-mean["E2DEPTH"])
    save_rows(out/"paper_results_comparison.csv", results)
    from manuscript_figures import figures
    figures(out,stationary_dir)
    if stationary_dir:
        print(f"Compared {len(results)} new-flight values with the paper. See paper_results_comparison.csv",flush=True)
        return
    failures=[r for r in results if r["status"]!="PASS"]
    print(f"Manuscript: {len(results)-len(failures)}/{len(results)} printed values match. See paper_results_comparison.csv",flush=True)
    if failures:raise RuntimeError(f"{len(failures)} manuscript values differ at published precision")

