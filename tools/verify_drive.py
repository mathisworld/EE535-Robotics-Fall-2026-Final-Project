"""Anonymous cold-cache check of both large Google Drive files. Never falls back to weights/."""
import argparse
import json
from pathlib import Path
import sys
import uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from assets import digest,fetch
from paths import ROOT
from distribution import weights as model_weights

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest",type=Path,default=ROOT/"outputs/drive_checks")
    args=parser.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    run=args.dest.resolve()/("anonymous-"+uuid.uuid4().hex)
    run.mkdir()
    rows=[]
    for name,weights in model_weights().items():
        entry=weights["selected"]
        result={"model":name,"url":entry["url"],"downloaded":False,"inference":False}
        try:
            p=fetch(entry,run)
            result.update(downloaded=True,bytes=p.stat().st_size,sha256=digest(p))
            import os
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
            import torch
            from full_train import model_and_opt
            from tune_features import deterministic
            deterministic()
            model,_=model_and_opt(name)
            ck=torch.load(p,map_location="cpu",weights_only=True)
            assert (ck["model"],ck["epoch"],ck["scale"])==(name,entry["epoch"],model.scale)
            model.net.load_state_dict(ck["state_dict"],strict=True)
            model.net.eval()
            with torch.inference_mode():
                channels=3 if name=="Monodepth2" else 5
                prediction=model.metric(model.forward(torch.zeros(1,channels,144,256,device="cuda"),None)[0])
                assert prediction.shape==(1,1,144,256) and torch.isfinite(prediction).all()
            result["inference"]=True
        except Exception as exc:
            result["error"]=str(exc)
        rows.append(result)
        print(json.dumps(result,ensure_ascii=False),flush=True)
    (run/"verification.json").write_text(json.dumps(rows,indent=2),encoding="utf-8")
    return 0 if all(r["inference"] for r in rows) else 1
if __name__=="__main__":sys.exit(main())
