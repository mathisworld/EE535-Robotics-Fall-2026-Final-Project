"""Fresh bright collection, full-network training and a disposable optimizer check."""
import shutil
import numpy as np
import torch
from paths import DATA,CONFIG_DIR,config,SPEED
from f1_depth_pf import read,records
from depth_pairs import save_rows
from collect_depth_split import commit_json
from full_train import model_and_opt,PLAN,forward_loss,save,restore
from tune_features import deterministic
from assets import prepare_models,digest

def train_check(out):
    from event_depth import voxel,EVENT
    from final_score import mono_input
    from depth_pairs import csv_rows
    from paths import ROOT
    root=ROOT/"outputs/paper/conditions/R1_day_low"
    pairs=csv_rows(root/"alignment.csv")[:4]
    raw=root/read(root/"captured.json")["take"]
    frames=list(records(raw/"frames.jsonl"))
    events=np.memmap(root/"events.bin",mode="r",dtype=EVENT)
    gt=torch.from_numpy(np.stack([np.load(raw/frames[int(p["source_frame"])]["depth"]) for p in pairs])).cuda()
    out.mkdir(parents=True,exist_ok=True)
    for m in ("E2DEPTH","Monodepth2"):
        deterministic()
        torch.use_deterministic_algorithms(False)  # Training policy used by the full-network run.
        net,opt=model_and_opt(m)
        if m=="Monodepth2":
            arr=np.stack([np.rint(mono_input(root/"mono"/f"{int(p['index']):04}.png")*255).astype("uint8") for p in pairs])
        else:
            arr=np.stack([voxel(events[int(p["event_begin"]):int(p["event_stop"])],int(p["end_ns"]),144,256) for p in pairs])
        x=torch.from_numpy(arr).cuda()[:,:,32:96,32:128]
        g=gt[:,32:96,32:128]
        net.net.train()
        opt.zero_grad(set_to_none=True)
        before=next(net.net.parameters()).detach().clone()
        loss,state=forward_loss(net,x[:2],g[:2])
        loss.backward();opt.step()
        delta=float((next(net.net.parameters()).detach()-before).abs().max())
        assert delta>0 and np.isfinite(delta)
        p=out/(m+".pt")
        save(p,net,opt,1,[], "disposable-training-check")
        again,second=model_and_opt(m)
        epoch,_=restore(p,again,second,"disposable-training-check")
        assert epoch==1 and torch.equal(next(again.net.parameters()),next(net.net.parameters())) and len(second.state)==len(opt.state)
        second.zero_grad(set_to_none=True)
        loss,_=forward_loss(again,x[2:],g[2:])
        loss.backward();second.step()
        assert next(iter(second.state.values()))["step"].item()==2
        commit_json(out/(m+".json"),dict(first_update_max_abs=delta,restored_epoch=epoch,resumed_optimizer_step=2))
        del net,opt,again,second
        torch.cuda.empty_cache()

def collect():
    from bright_capture import capture
    from bright_samples import prepare
    from tune_pf import inputs
    from depth_pairs import csv_rows
    DATA.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(CONFIG_DIR/"training_plan.json",DATA/"training_plan.json")
    manifest=[]
    for route in config("training_routes.json"):
        raw=capture(DATA,route)
        row=prepare(DATA,route,raw);manifest.append(row)
        if route["split"]=="val":
            pairs=csv_rows(DATA/row["pairs_relative"])
            inp=inputs(raw,pairs,route["xy"])
            frames=list(records(raw/"frames.jsonl"))
            gt=np.array([frames[int(p["source_frame"])]["vehicle"]["xyz_m"][:2] for p in pairs])
            pf=DATA/"pf";pf.mkdir(exist_ok=True)
            np.savez(pf/(route["id"]+"_inputs.npz"),**inp)
            np.savez(pf/(route["id"]+"_reference.npz"),gt_xy=gt)
    save_rows(DATA/"split_manifest.csv",manifest)
    print("Generated pairs:",{s:sum(int(r["pairs"]) for r in manifest if r["split"]==s) for s in ["train","val"]},flush=True)

def train():
    import full_inputs,full_train
    full_inputs.prepare(DATA)
    for m in ("Monodepth2","E2DEPTH"):full_train.run(DATA,m)
    return {m:read(DATA/m/"selection.json")["checkpoint"] for m in ("Monodepth2","E2DEPTH")}

