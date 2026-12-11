import time
import shutil
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from collect_depth_split import commit_json
from depth_pairs import save_rows
from f1_depth_pf import read, CONFIG
from finetune_e2depth import sha
from paths import ASSETS, SCALES
from tune_pf import TRAIN, VAL
from tune_features import DepthModel, raw_sequence
from paths import DATA
from tune_pf import FastMap, trajectory, rmse, sources
from tune_models import depth_scores


PLAN=dict(epochs=60,candidates=list(range(0,61,5)),early_stopping=False,seed=535,
    train_hw=[64,96],validation_hw=[144,256],event_batch_flights=8,tbptt=4,rgb_batch=32,
    lr={"E2DEPTH":1.e-5,"Monodepth2":1.e-5},optimizer="AdamW, weight decay 1e-4, clip global grad norm 5",
    precision="BF16 autocast, FP32 master parameters, metrics and loss; FP32 validation",
    target="all valid finite 2..80 m pixels SmoothL1 (beta 1 m), plus 0.25 far hinge on 80<GT<65504",
    mono_scales=[0,1,2,3],scale_loss="mean of four losses, bilinear upsampling each metric depth to crop GT",
    selection="minimum unweighted six-route mean planar PF RMSE, ties earliest",
    pf_inputs="pf",pf=CONFIG)

def model_and_opt(name):
    # Use only the official weight loader. No feature cache or output-only optimizer is used.
    model=DepthModel(ASSETS,name)
    if name=="Monodepth2":
        model.scale=SCALES[name]["scale"]
        model.net["encoder"].encoder.fc=nn.Identity()
        # Match the previous evaluator's NumPy float32 uint8/255 rounding exactly.
        model.rgb_unit=torch.from_numpy(np.arange(256,dtype=np.float32)/255).cuda()
    model.net.requires_grad_(True)
    model.net.to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.net.parameters(),lr=PLAN["lr"][name],weight_decay=1e-4,fused=True)
    return model,opt

def gpu_array(path):
    return torch.from_numpy(np.load(path,mmap_mode="c")).cuda()

def load_inputs(out,name):
    result={}
    for n in TRAIN:
        root=out/"inputs"/n
        x=gpu_array(root/("events.npy" if name=="E2DEPTH" else "rgb.npy"))
        if name=="Monodepth2":
            x=x.permute(0,3,1,2)
        result[n]=(x,gpu_array(root/"gt.npy"))
    return result

def depth_loss(pred,gt):
    valid=torch.isfinite(gt)&(gt>=2)&(gt<=80)
    far=torch.isfinite(gt)&(gt>80)&(gt<65504)
    safe=torch.where(valid,gt,pred.detach())
    a=F.smooth_l1_loss(pred,safe,reduction="none").sum((1,2))/valid.sum((1,2)).clamp_min(1)
    b=(torch.relu(50-pred)*far).sum((1,2))/far.sum((1,2)).clamp_min(1)
    return (a+.25*b).sum()

def forward_loss(model,x,g,state=None):
    x=x.contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        if model.name=="E2DEPTH":
            q,state=model.net(x,state)
            outputs=[q]
        else:
            feats=model.net["encoder"](model.rgb_unit[x.long()])
            d=model.net["decoder"](feats)
            outputs=[d["disp",s] for s in PLAN["mono_scales"]]
    loss=0.
    for q in outputs:
        pred=model.metric(q.float())
        if pred.shape[-2:]!=g.shape[-2:]:
            pred=F.interpolate(pred,size=g.shape[-2:],mode="bilinear",align_corners=False)
        loss=loss+depth_loss(pred[:,0],g)/len(outputs)
    return loss,state

def update(opt,net,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
    opt.step()
    return grad

def crop(data,n,epoch):
    x,g=data[n]
    rng=np.random.default_rng([PLAN["seed"],int(n[1:]),epoch])
    top=int(rng.integers(20,73))
    left=int(rng.integers(0,161))
    return x[:,:,top:top+64,left:left+96],g[:,top:top+64,left:left+96]

def parameter_audit(out,model,opt,source):
    net=model.net
    named=dict(net.named_parameters())
    params=[p for group in opt.param_groups for p in group["params"]]
    ids={id(p) for p in params}
    missing=[n for n,p in named.items() if id(p) not in ids or not p.requires_grad]
    total=sum(p.numel() for p in named.values())
    counts=dict(total=total,trainable=sum(p.numel() for p in named.values() if p.requires_grad),
                optimizer=sum(p.numel() for p in params),missing=missing,tensors=len(named),
                removed_non_depth_classifier=(["encoder.encoder.fc.weight","encoder.encoder.fc.bias"] if model.name=="Monodepth2" else []))
    print(model.name,counts,flush=True)
    commit_json(out/model.name/"parameters.json",counts)
    assert total==counts["trainable"]==counts["optimizer"] and len(params)==len(ids)==len(named) and not missing
    net.train()
    x,g=crop(source,"T1",0)
    before={n:p.detach().clone() for n,p in named.items()}
    # Use two contiguous windows so the recurrent-to-recurrent slices can receive gradient.
    part=len(x)//2
    if model.name=="E2DEPTH":
        loss,state=forward_loss(model,x[part:part+1],g[part:part+1])
        second,_=forward_loss(model,x[part+1:part+2],g[part+1:part+2],state)
        loss=(loss+second)/2
    else:
        loss,_=forward_loss(model,x[part:part+4],g[part:part+4])
        loss=loss/4
    loss.backward()
    rows=[]
    for n,p in named.items():
        grad=p.grad
        rows.append(dict(parameter=n,count=p.numel(),gradient_max_abs=0. if grad is None else grad.abs().max().item(),
                         gradient_finite=grad is not None and bool(torch.isfinite(grad).all())))
    torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
    opt.step()
    for row in rows:
        n=row["parameter"]
        row["weight_max_change"]=(named[n].detach()-before[n]).abs().max().item()
    save_rows(out/model.name/"gradient_audit.csv",rows)
    assert all(r["gradient_finite"] and r["gradient_max_abs"]>0 and r["weight_max_change"]>0 for r in rows),[r for r in rows if not (r["gradient_finite"] and r["gradient_max_abs"]>0 and r["weight_max_change"]>0)]
    commit_json(out/model.name/"gradient_verified.json",dict(passed=True,tensors=len(rows),discarded_smoke_update=True,
                gradient_audit_sha256=sha(out/model.name/"gradient_audit.csv")))
    print(model.name,"every parameter tensor passed smoke step",len(rows),flush=True)

def train_epoch(model,opt,data,epoch):
    model.net.train().to(memory_format=torch.channels_last)
    total=updates=0
    loss_sum=torch.zeros((),device="cuda")
    rng=np.random.default_rng([535,epoch])
    if model.name=="Monodepth2":
        crops=[crop(data,n,epoch) for n in TRAIN]
        x=torch.cat([c[0] for c in crops])
        gt=torch.cat([c[1] for c in crops])
        for idx in np.array_split(rng.permutation(len(x)),int(np.ceil(len(x)/PLAN["rgb_batch"]))):
            loss,_=forward_loss(model,x[idx],gt[idx])
            update(opt,model.net,loss/len(idx))
            loss_sum+=loss.detach()
            total+=len(idx)
            updates+=1
    else:
        order=sorted(TRAIN,key=lambda n:len(data[n][0])+rng.uniform(-20,20))
        groups=[order[k:k+8] for k in range(0,len(order),8)]
        rng.shuffle(groups)
        for names in groups:
            names.sort(key=lambda n:len(data[n][0]),reverse=True)
            crops=[crop(data,n,epoch) for n in names]
            lengths=[len(c[0]) for c in crops]
            # Each batch lane is one flight, never replaced with another flight.
            x=torch.nn.utils.rnn.pad_sequence([c[0] for c in crops])
            gt=torch.nn.utils.rnn.pad_sequence([c[1] for c in crops])
            state=None
            for first in range(0,len(x),PLAN["tbptt"]):
                loss=0.
                count=0
                for i in range(first,min(first+PLAN["tbptt"],len(x))):
                    b=sum(i<length for length in lengths)
                    if state is not None and b<state[0][0].shape[0]:
                        state=[(h[:b],c[:b]) for h,c in state]
                    current,state=forward_loss(model,x[i,:b],gt[i,:b],state)
                    loss=loss+current
                    count+=b
                update(opt,model.net,loss/count)
                state=[(h.detach(),c.detach()) for h,c in state]
                loss_sum+=loss.detach()
                total+=count
                updates+=1
    value=loss_sum.item()/total
    assert total==6576 and np.isfinite(value)
    return dict(epoch=epoch,samples=total,updates=updates,loss_m=value)

def evaluate(out,model,epoch,raymap,reload=False):
    root=out/model.name/("reloaded" if reload else f"eval_{epoch:02}")
    root.mkdir(exist_ok=True)
    model.net.eval().to(memory_format=torch.contiguous_format)
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    source=sources() if reload else None
    results=[]
    with torch.inference_mode():
        for n in VAL:
            if reload:
                seq=(x for _,x in raw_sequence(model.name,source[n]))
            else:
                folder=out/"inputs"/n
                raw=gpu_array(folder/("events.npy" if model.name=="E2DEPTH" else "rgb.npy"))
                seq=(a[None] for a in raw) if model.name=="E2DEPTH" else (
                    model.rgb_unit[a.permute(2,0,1).contiguous().long()][None] for a in raw)
            state=None
            frames=[]
            for x in seq:
                q,state=model.forward(x,state)
                frames.append(model.metric(q)[0,0].cpu().numpy())
            depth=np.stack(frames)
            gt=np.load(out/"inputs"/n/"gt.npy",mmap_mode="r")
            with np.load(out/"pf"/f"{n}_inputs.npz") as f: inp=dict(f)
            v,u=int(inp["v"]),inp["u"]
            _,est=trajectory(raymap,inp,depth[:,v,u])
            with np.load(out/"pf"/f"{n}_reference.npz") as f: pos=rmse(est,f["gt_xy"])
            results.append(dict(model=model.name,epoch=epoch,route=n,frames=len(gt),pf_rmse_m=pos,
                              **depth_scores(depth,gt,v,u,inp["factors"])))
            np.save(root/f"{n}_prediction.npy",depth)
            np.save(root/f"{n}_trajectory.npy",est)
    save_rows(root/"routes.csv",results)
    summary=dict(epoch=epoch,mean_pf_rmse_m=float(np.mean([r["pf_rmse_m"] for r in results])),routes=results)
    commit_json(root/"summary.json",summary)
    print(model.name,"reload" if reload else "validation",epoch,summary["mean_pf_rmse_m"],flush=True)
    torch.use_deterministic_algorithms(False)
    return summary

def save(path,model,opt,epoch,history,digest):
    temp=path.with_suffix(".tmp")
    torch.save(dict(state_dict=model.net.state_dict(),model=model.name,optimizer=opt.state_dict(),epoch=epoch,
                    history=history,protocol_sha256=digest,scale=model.scale),temp)
    temp.replace(path)

def restore(path,model,opt,digest):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    assert ck["model"]==model.name and ck["protocol_sha256"]==digest and ck["scale"]==model.scale
    model.net.load_state_dict(ck["state_dict"],strict=True)
    if opt is not None: opt.load_state_dict(ck["optimizer"])
    return ck["epoch"],ck["history"]

def run(out,name):
    torch.set_num_threads(2)
    torch.manual_seed(535)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    root=out/name
    cp=root/"checkpoints"
    cp.mkdir(parents=True,exist_ok=True)
    plan=dict(**PLAN,data=str(DATA.resolve()),pairs_sha256={n:sha(DATA/"common"/n/"pairs.csv") for n in TRAIN+VAL},
              scale_mono=SCALES["Monodepth2"]["scale"])
    if (out/"protocol.json").exists(): assert read(out/"protocol.json")==plan
    else: commit_json(out/"protocol.json",plan)
    digest=sha(out/"protocol.json")
    data=load_inputs(out,name)
    raymap=FastMap(out)
    model,opt=model_and_opt(name)
    current=cp/"latest.pt"
    if current.exists():
        epoch,history=restore(current,model,opt,digest)
    else:
        if not (root/"gradient_verified.json").exists():
            parameter_audit(out,model,opt,data)
            del model,opt
            model,opt=model_and_opt(name)
        assert sha(root/"gradient_audit.csv")==read(root/"gradient_verified.json")["gradient_audit_sha256"]
        epoch,history=0,[]
        save(current,model,opt,epoch,history,digest)
    while True:
        if epoch in PLAN["candidates"]:
            candidate=cp/f"epoch_{epoch:02}.pt"
            if not candidate.exists():
                temp=candidate.with_suffix(".tmp")
                shutil.copyfile(current,temp)
                temp.replace(candidate)
            if not (root/f"eval_{epoch:02}"/"summary.json").exists():
                evaluate(out,model,epoch,raymap)
        if epoch==60: break
        epoch+=1
        start=time.perf_counter()
        log=train_epoch(model,opt,data,epoch)
        log["training_s"]=time.perf_counter()-start
        history.append(log)
        save(current,model,opt,epoch,history,digest)
        save_rows(root/"training.csv",history)
        print(name,log,flush=True)
    candidates=[read(root/f"eval_{e:02}"/"summary.json") for e in PLAN["candidates"]]
    best=min(candidates,key=lambda c:(c["mean_pf_rmse_m"],c["epoch"]))
    path=cp/f"epoch_{best['epoch']:02}.pt"
    del model,opt,data
    torch.cuda.empty_cache()
    model,_=model_and_opt(name)
    selected,_=restore(path,model,None,digest)
    check=evaluate(out,model,selected,raymap,True)
    delta=max(abs(a["pf_rmse_m"]-b["pf_rmse_m"]) for a,b in zip(check["routes"],best["routes"]))
    diff=max(float(np.max(np.abs(np.load(root/"reloaded"/f"{n}_prediction.npy")-
               np.load(root/f"eval_{selected:02}"/f"{n}_prediction.npy")))) for n in VAL)
    assert diff<=1e-4 and delta<=1e-6
    commit_json(root/"selection.json",dict(checkpoint=str(path.resolve()),sha256=sha(path),selected_epoch=selected,
                completed_epochs=60,mean_pf_rmse_m=best["mean_pf_rmse_m"],reload_depth_delta_m=diff,reload_pf_delta_m=delta))
