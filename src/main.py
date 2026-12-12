import argparse
import os
import sys
import time
from paths import ROOT
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

def main():
    parser=argparse.ArgumentParser(description="EE535 depth and map localization reproduction")
    parser.add_argument("mode",nargs="?",default="paper",choices=["setup","simulator","paper","subset","smoke","reflight","evaluate","train","full","train-check"])
    parser.add_argument("--output",type=__import__("pathlib").Path,help="fresh or resumable paper output directory")
    parser.add_argument("--target",choices=["paper","reflight"],default="paper")
    parser.add_argument("--route",choices=["R1","R2","R3"])
    parser.add_argument("--light",choices=["day","deep_night"])
    parser.add_argument("--speed",choices=["low","high"])
    parser.add_argument("--model",choices=["E2DEPTH","Monodepth2"])
    parser.add_argument("--check",action="store_true",help="exit simulator mode after sensor and lighting validation")
    args=parser.parse_args()
    if args.check and args.mode!="simulator":parser.error("--check requires simulator mode")
    selection=[args.route,args.light,args.speed,args.model]
    if any(selection) and args.mode not in ("subset","reflight"):parser.error("Filters require subset or reflight mode")
    if args.mode=="reflight" and args.model:parser.error("Reflight evaluates both models together")
    if args.mode=="subset" and not any(selection):parser.error("Select a model, route, light, or speed")
    if args.output and args.mode not in ("paper","subset","reflight"):parser.error("--output requires paper, subset or reflight")
    start=time.monotonic()
    mode_dir="reflight" if args.mode=="evaluate" else args.mode
    out=(args.output.resolve() if args.output else ROOT/"outputs"/mode_dir)
    if args.mode=="subset" and not args.output:
        out=out/"_".join(v or "all" for v in selection)
    if args.mode=="reflight" and any(selection) and not args.output:
        out=out/"_".join(v or "all" for v in selection[:3])
    print(f"Mode: {args.mode}\nOutputs: {out}",flush=True)
    import torch
    if args.mode!="simulator" and not torch.cuda.is_available():raise RuntimeError("A CUDA-capable NVIDIA GPU and driver compatible with PyTorch cu124 are required.")
    print("Python",sys.version.split()[0],"PyTorch",torch.__version__,"CUDA",torch.version.cuda,(torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"),flush=True)
    if args.mode=="setup":
        from setup_assets import setup
        setup(args.target)
    elif args.mode=="simulator":
        from simulation import launch
        launch(out,args.check)
    elif args.mode in ("paper","subset"):
        from paper import run
        run(out,*selection)
    elif args.mode=="train-check":
        from training import train_check
        train_check(out)
    else:
        from simulation import run
        run(args.mode,out,route=args.route,light=args.light,speed=args.speed)
    print(f"Finished in {time.monotonic()-start:.1f} s. Outputs: {out}",flush=True)
if __name__=="__main__":main()
