"""Compare the compiled map and NumPy filter for 12 actual evaluation updates."""
from pathlib import Path
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from paths import ROOT,MAP
from f1_depth_pf import RayMap,CONFIG,read,run_filter
from tune_pf import FastMap,inputs
from depth_pairs import csv_rows

def run(out):
    root=out/"conditions/R1_day_high"
    raw=root/read(root/"captured.json")["take"]
    rows=csv_rows(root/"alignment.csv")[:12]
    data=inputs(raw,rows,read(raw/"waypoints.json")["xy"])
    z=np.load(root/"observations.npy",mmap_mode="r")[:len(rows),3]
    z=np.where(np.isfinite(z)&(z>0)&(z<=CONFIG["max_range_m"]),z,np.nan)
    maps=[FastMap(out/"native"),RayMap(read(MAP)["objects"],CONFIG["max_range_m"])]
    trajectories=[]
    for m in maps:
        _,est,_,_=run_filter(m,data["t"],z,data["bearings"],data["mount"],data["initial"],data["steps"],CONFIG)
        trajectories.append(est)
    delta=np.abs(trajectories[0]-trajectories[1])
    np.testing.assert_allclose(*trajectories,atol=1e-10,rtol=1e-12)
    result=dict(updates=len(rows),particles=CONFIG["particles"],seed=CONFIG["seed"],max_xy_component_difference_m=float(delta[:,:2].max()),max_yaw_difference_rad=float(delta[:,2].max()))
    (out/"native_comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)

if __name__=="__main__":run(Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/"outputs/paper")

