import numpy as np
import matplotlib.pyplot as plt
from paths import ROOT,MAP
from f1_depth_pf import read
from depth_pairs import csv_rows
from final_plots import base

def plot(out,names):
    from plot_style import paper_style
    paper_style()
    groups=[[],[],[]]
    for path in sorted((ROOT/"config/collection_tracks").glob("*.csv")):
        rows=csv_rows(path)
        groups[path.stem.startswith("V")].append(np.array([[float(r["x_m"]),float(r["y_m"])] for r in rows]))
    final_names=[]
    for route in sorted({name.split("_")[0] for name in names}):
        candidates=[name for name in names if name.startswith(route+"_")]
        name=next((n for n in candidates if n.endswith("_day_low")),candidates[0])
        final_names.append(name)
        rows=csv_rows(out/"conditions"/name/"gt_trajectory.csv")
        groups[2].append(np.array([[float(r["x_m"]),float(r["y_m"])] for r in rows if r["evaluation"]=="1"]))
    final_title="Final daylight, 1 m/s" if all(n.endswith("_day_low") for n in final_names) else ", ".join(final_names)
    objects=read(MAP)["objects"]
    xy=np.concatenate([np.array(o["xy"]) for o in objects]+sum(groups,[]))
    lim=[xy[:,1].min()-3,xy[:,1].max()+3,xy[:,0].min()-3,xy[:,0].max()+3]
    fig,axes=plt.subplots(2,2,figsize=(11,9),layout="constrained")
    for idx,(ax,title) in enumerate(zip(axes.flat,["Bright training","Bright validation",final_title,"All routes"])):
        base(ax,objects,lim)
        for i,group in enumerate(groups):
            if idx in (i,3):
                for q in group:ax.plot(q[:,1],q[:,0],lw=.9,c=["#4676aa","#198260","#c4512e"][i])
        ax.set_title(title)
    for ext in ("png","pdf"):fig.savefig(out/("data_collection_routes."+ext))
    plt.close(fig)
