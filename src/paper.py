"""Evaluate the recorded inputs, then compare numeric columns against the published tables."""
from pathlib import Path
import json
import zipfile
from collections import defaultdict
import numpy as np
import torch
from assets import fetch, prepare_models, digest
from distribution import weights, catalog, unpack_flight
from paths import ROOT,config,CONFIG_DIR
from final_score import score,infer,MODELS,depth_score
from full_train import model_and_opt
from tune_features import deterministic
from tune_pf import FastMap
from split_baseline import ray_geometry
from depth_pairs import csv_rows,save_rows
from f1_depth_pf import read,records,CONFIG
from collect_depth_split import commit_json

def models(selected,custom=None,names=MODELS):
    result={}
    deterministic()
    for name in names:
        model,opt=model_and_opt(name)
        del opt
        if selected:
            entry=weights()[name]["selected"]
            path=Path(custom[name]) if custom else ROOT/entry["path"]
            if not custom and digest(path)!=entry["sha256"]:raise ValueError(f"Checksum mismatch: {path}")
            ck=torch.load(path,map_location="cpu",weights_only=True)
            assert ck["model"]==name and ck["scale"]==model.scale
            if not custom:assert ck["epoch"]==entry["epoch"]
            model.net.load_state_dict(ck["state_dict"],strict=True)
        model.net.eval().requires_grad_(False).to(memory_format=torch.contiguous_format)
        result[name]=model
    return result

def details(root,initial,selected,raymap,prepared,epochs):
    raw=root/read(root/"captured.json")["take"]
    score(root,selected,raymap,prepared=prepared)
    pairs=csv_rows(root/"alignment.csv")
    if not all((root/"four"/f).is_file() for f in ("depth_metrics.csv","rays.csv")):
        store=root/"four"
        store.mkdir(exist_ok=True)
        depths={}
        pretrained=infer(root,pairs,initial,suffix="_epoch0.npy")
        for m in MODELS:
            depths[m+"_0"]=pretrained[m]
            depths[m+"_"+str(epochs[m])]=np.load(root/(m+"_depth.npy"),mmap_mode="r")
        frames=list(records(raw/"frames.jsonl"))
        gt=np.stack([np.load(raw/frames[int(p["source_frame"])]["depth"]) for p in pairs])
        _,_,u,v,factors=ray_geometry(raw)
        depth_score(store,pairs,depths,gt,dict(u=u,v=v,factors=factors))
    from paper_figures import qualitative,depth_figure
    from plot_style import paper_style
    font=paper_style()
    figure_files=["localization_overlay","localization_six_panels","localization_error_time","depth_comparison"]
    marker=root/"paper_figures.json"
    if (not marker.is_file() or read(marker).get("font")!=font or
        not all((root/(name+"."+ext)).is_file() for name in figure_files for ext in ("png","pdf"))):
        qualitative(root)
        depth_figure(root,epochs)
        commit_json(marker,dict(font=font,panels=6))
    return pairs

def summarize(out,names,paper):
    loc=[];dep=[]
    for n in names:
        folder=out/"conditions"/n
        route,ls=n.split("_",1);light,speed=ls.rsplit("_",1)
        meta=dict(condition=n,route=route,light=light,speed=speed,flight_id=n)
        if paper:meta.update(config("flight_provenance.json")[n])
        else:meta.update(source_run=out.name,provenance="new")
        loc.extend(dict(meta,**r) for r in csv_rows(folder/"location_metrics.csv"))
        pairs=csv_rows(folder/"alignment.csv")
        two={r["model"]:int(r["common_pixels"]) for r in csv_rows(folder/"depth_metrics.csv")}
        for r in csv_rows(folder/"four/depth_metrics.csv"):
            m,e=r.pop("model").rsplit("_",1)
            dep.append(dict(meta,model=m,epoch=e,state="selected_finetuned" if int(e) else "official_initialization",
                score_times=len(pairs),empty_event_windows=sum(p["event_begin"]==p["event_stop"] for p in pairs),
                prediction_missing_rate=1-float(r["prediction_valid_rate"]),selected_two_model_common_pixels=two[m],
                common_mask_pixels_lost=two[m]-int(r["common_pixels"]),**r))
    for table,rows,ids,metrics,summary in [
        ("location_72",loc,["method"],["planar_rmse_m","final_error_m","yaw_rmse_deg","valid_observation_rate"],"location_summary"),
        ("depth_four_state_48",dep,["model","epoch"],["common_rmse_m","common_mae_m","prediction_valid_rate","ray_horizontal_mae_m"],"depth_four_state_summary")]:
        filename=table if len(names)==12 else ("location_6methods" if table=="location_72" else "depth_four_states")
        save_rows(out/(filename+".csv"),rows)
        grouped=defaultdict(list)
        for r in rows:grouped[tuple(r[k] for k in ["light","speed"]+ids)].append(r)
        agg=[]
        for key,group in grouped.items():
            a=dict(zip(["light","speed"]+ids,key));a["routes"]=len(group)
            for metric in metrics:
                vals=[float(r[metric]) for r in group if r[metric]!=""]
                a["mean_route_"+metric]=np.mean(vals) if vals else ""
            agg.append(a)
        save_rows(out/(summary+".csv"),agg)
    matrix=[]
    for light in ("day","deep_night"):
        for speed in ("low","high"):
            group=[r for r in dep if r["light"]==light and r["speed"]==speed]
            if not group:continue
            row=dict(light=light,speed=speed)
            for model in MODELS:
                for epoch in sorted({int(r["epoch"]) for r in group if r["model"]==model}):
                    values=[float(r["common_rmse_m"]) for r in group if r["model"]==model and int(r["epoch"])==epoch]
                    row[f"{model}_epoch{epoch}_mean_route_common_rmse_m"]=float(np.mean(values))
            matrix.append(row)
    save_rows(out/"pretrained_depth_rmse_matrix.csv",matrix)


def compare(out,names=None):
    audits=[];maxdiff={}; failures=[]
    for table,ids in [("location_72",["condition","method"]),("depth_four_state_48",["condition","model","epoch"])]:
        filename=table if not names or len(names)==12 else ("location_6methods" if table=="location_72" else "depth_four_states")
        actual=csv_rows(out/(filename+".csv"))
        ref=csv_rows(ROOT/"reference_results"/(table+".csv"))
        if names is not None:
            ref=[row for row in ref if row["condition"] in names]
        def index(rows):
            keyed={tuple(r[k] for k in ids):r for r in rows}
            if len(keyed)!=len(rows):raise ValueError("Duplicate combinations in "+table)
            return keyed
        a,b=index(actual),index(ref)
        assert a.keys()==b.keys() and len(a)==(len(names) if names else 12)*(6 if table=="location_72" else 4)
        maximum=0
        for key in a:
            delta=0.;bad=[]
            for k,v in b[key].items():
                got=a[key][k]
                try:x,y=float(v),float(got)
                except ValueError:
                    if got!=v:bad.append(k)
                    continue
                err=abs(x-y)
                delta=max(delta,err)
                if not np.isfinite(err) or format(x,".3f")!=format(y,".3f"):bad.append(k)
            maximum=max(maximum,delta)
            audits.append(dict(table=table,key="|".join(key),max_absolute_difference=delta,matching_3_decimals=not bad,different_columns="|".join(bad)))
            if bad:failures.append(key)
        maxdiff[table]=maximum
    save_rows(out/"reference_comparison.csv",audits)
    commit_json(out/"verification.json",dict(rows=len(audits),different_rows=len(failures),maximum_absolute_difference=maxdiff))
    return len(failures)

def run(out,route=None,light=None,speed=None,model=None):
    assert config("pf.json")==CONFIG
    prepare_models()
    entry=catalog()["A01"]
    archive=fetch(entry)
    out.mkdir(parents=True,exist_ok=True)
    native=FastMap(out/"native")
    model_names=[model] if model else MODELS
    init,sel=models(False,names=model_names),models(True,names=model_names)
    epochs={m:weights()[m]["selected"]["epoch"] for m in MODELS}
    names=list(config("flight_provenance.json"))
    def selected_flight(name):
        r,condition=name.split("_",1)
        l,s=condition.rsplit("_",1)
        return (not route or route==r) and (not light or light==l) and (not speed or speed==s)
    names=[name for name in names if selected_flight(name)]
    if not names:raise ValueError("No matching flight")
    identity=dict(bundle_sha256=entry["sha256"],conditions=names,model=model,
                  selected_sha256={m:weights()[m]["selected"]["sha256"] for m in model_names},pf=CONFIG)
    receipt=out/"replay_inputs.json"
    if receipt.exists() and read(receipt)!=identity:
        raise ValueError("Output directory belongs to a different selection. Choose a new --output.")
    commit_json(receipt,identity)
    solo_rows=[]
    with zipfile.ZipFile(archive) as z:
        for m in ("map.json","camera.json","pf.json","airsim_settings.json","meter_conversion.json","routes.json"):
            assert json.loads(z.read("config/"+m))==config(m)
        for name in names:
            root=unpack_flight(z,name,out,entry["sha256"])
            from check_inputs import check
            check(root)
            print("Evaluating",name,flush=True)
            if model:
                pairs=csv_rows(root/"alignment.csv")
                raw=root/read(root/"captured.json")["take"]
                frames=list(records(raw/"frames.jsonl"))
                gt=np.stack([np.load(raw/frames[int(p["source_frame"])]["depth"]) for p in pairs])
                predictions={}
                for epoch,nets in [(0,init),(epochs[model],sel)]:
                    predictions[model+"_"+str(epoch)]=infer(root,pairs,nets,suffix=f"_subset_{epoch}.npy")[model]
                _,_,u,v,factors=ray_geometry(raw)
                solo=root/("subset_"+model)
                solo.mkdir(exist_ok=True)
                depth_score(solo,pairs,predictions,gt,dict(u=u,v=v,factors=factors))
                solo_rows.extend(dict(condition=name,**row) for row in csv_rows(solo/"depth_metrics.csv"))
            else:
                details(root,init,sel,native,True,epochs)
    if model:
        save_rows(out/"single_model_depth.csv",solo_rows)
        return
    from route_plot import plot
    plot(out,names)
    summarize(out,names,True)
    differences=compare(out,names)
    if len(names)==12:
        from manuscript import evaluate
        evaluate(out,native,sel)
    if differences:raise RuntimeError(f"{differences} reference rows differ. See {out/'reference_comparison.csv'}")

