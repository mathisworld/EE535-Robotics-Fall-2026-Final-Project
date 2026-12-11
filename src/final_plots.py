import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from paths import MAP
from final_sensors import image
from event_depth import EVENT
from f1_depth_pf import read


COLORS={"Command":"#666666","GT depth":"#007c83","LiDAR":"#2369ae","Monodepth2":"#dd6723",
        "E2DEPTH":"#bd3281","Stereo":"#72942e"}

def base(ax,objects,view=None):
    polys=[np.array(o["xy"])[:,::-1] for o in objects]
    ax.add_collection(PolyCollection(polys,facecolor="#e3e7e8",edgecolor="#aebabc",linewidth=.6))
    if view is None:
        pts=np.concatenate(polys)
        view=[pts[:,0].min()-4,pts[:,0].max()+4,pts[:,1].min()-4,pts[:,1].max()+4]
    ax.set(xlim=view[:2],ylim=view[2:],aspect="equal",xlabel="East y (m)",ylabel="North x (m)")
    ax.grid(alpha=.18)

def flight_figures(root,raw,pairs,depths,depth_gt,sample,est,gt,inputs):
    objects=read(MAP)["objects"]
    from final_score import METHODS
    all_xy=np.concatenate([gt[:,:2]]+[v[:,:2] for v in est.values()])
    view=[all_xy[:,1].min()-3,all_xy[:,1].max()+3,all_xy[:,0].min()-3,all_xy[:,0].max()+3]
    view[2]-=2
    view[3]+=2
    def mapped(name,methods):
        fig,axes=plt.subplots(1,2,figsize=(12,5.2),layout="constrained",gridspec_kw={"width_ratios":[1.2,1]})
        for ax,limits in zip(axes,[None,view]):
            base(ax,objects,limits)
            ax.plot(gt[:,1],gt[:,0],"k-",linewidth=2.6,label="AirSim GT",zorder=3)
            for m in methods:
                q=est[m]
                ax.plot(q[:,1],q[:,0],lw=1.45,c=COLORS[m],label=m,zorder=4,alpha=.86)
            if not methods:
                for p in read(raw/"phases.json"):
                    if p["phase"] in ("takeoff_start","landing_end"):
                        x,y=p["gt"]["xyz_m"][:2]
                        ax.scatter(y,x,s=28,marker="x",label=p["phase"].replace("_"," "),color="#59636e")
        axes[0].set_title("Full map")
        axes[1].set_title("Evaluation segment")
        fig.suptitle(root.name.replace("_"," · "))
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside lower center",ncols=7,fontsize=8)
        fig.savefig(root/(name+".png"),dpi=125)
        plt.close(fig)
    mapped("gt_trajectory",[])
    mapped("comparison",METHODS)
    for m in METHODS:
        mapped(m.replace(" ","_")+"_vs_gt",[m])
    seconds=(inputs["t"]-inputs["t"][0])*1.e-9
    fig,ax=plt.subplots(figsize=(9,4),layout="constrained")
    for m in METHODS:
        ax.plot(seconds,np.linalg.norm(est[m][:,:2]-gt[:,:2],axis=1),label=m,c=COLORS[m])
    ax.set(title=root.name,xlabel="Evaluation time (s)",ylabel="Planar position error (m)")
    ax.legend(ncols=3)
    ax.grid(alpha=.2)
    fig.savefig(root/"position_error.png",dpi=135)
    plt.close(fig)
    k=len(pairs)//2
    p=pairs[k]
    stream=np.memmap(root/"events.bin",dtype=EVENT,mode="r") if (root/"events.bin").stat().st_size else np.empty(0,EVENT)
    ev=stream[int(p["event_begin"]):int(p["event_stop"])]
    canvas=np.zeros((144,256,3),np.uint8)
    canvas[ev["y"],ev["x"]]=np.where(ev["p"][:,None]>0,[255,124,45],[38,185,255])
    fig,ax=plt.subplots(1,5,figsize=(15,3),layout="constrained")
    ax[0].imshow(image(root/"mono"/f"{k:04}.png"))
    ax[1].imshow(canvas)
    for axis,arr in zip(ax[2:],[depth_gt[k],depths["Monodepth2"][k],depths["E2DEPTH"][k]]):
        im=axis.imshow(np.ma.masked_where(~np.isfinite(arr)|(arr>=65504),arr),cmap="viridis",vmin=2,vmax=80)
    for axis,title in zip(ax,["Monodepth2 RGB","Events · 50 ms","GT DepthPlanar","Monodepth2","E2DEPTH"]):
        axis.set_title(title)
        axis.axis("off")
    fig.colorbar(im,ax=ax[2:].tolist(),label="Axial depth (m)",shrink=.7,extend="both")
    fig.suptitle(f"{root.name}   |   {p['end_ns']} ns")
    fig.savefig(root/"sensor_depth.png",dpi=140)
    plt.close(fig)
    particle_examples(root,objects,gt,inputs)

def particle_examples(root,objects,gt,inputs):
    from f1_depth_pf import RayMap,CONFIG
    from depth_pairs import save_rows
    with np.load(root/"gt_pf_particles.npz") as particles:
        keys=sorted((key for key in particles.files if key.isdecimal()),key=int)
        names=[keys[0],keys[len(keys)//2],keys[-1]]
        fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
        for ax,key in zip(axes,names):
            p=particles[key]
            g=gt[int(key)]
            base(ax,objects,[g[1]-6,g[1]+6,g[0]-6,g[0]+6])
            ax.scatter(p[:,1],p[:,0],s=3,alpha=.35,c=p[:,3],cmap="plasma")
            ax.scatter(g[1],g[0],marker="x",color="black",label="GT")
            ax.set_title(f"Update {key}")
        fig.savefig(root/"particles.png",dpi=110)
        plt.close(fig)
    ob=np.load(root/"observations.npy")[:,3]
    k=int(np.argmax(np.sum((ob>0)&(ob<=50),axis=1)))
    origin=gt[k]
    hypotheses=np.stack([origin,origin+[1.,2.,0.]])
    pred=RayMap(objects,CONFIG["max_range_m"]).predict(hypotheses,inputs["bearings"],inputs["mount"])[1]
    save_rows(root/"candidate_ranges.csv",[dict(sensor_ns=int(inputs["t"][k]),bearing_deg=angle,
             observed_m=z,map_at_gt_m=a,map_at_offset_1m_north_2m_east_m=b)
             for angle,z,a,b in zip(CONFIG["nominal_bearings_deg"],ob[k],*pred)])
