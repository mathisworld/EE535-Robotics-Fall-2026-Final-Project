"""Assemble the paper figure subjects using recorded inputs and freshly generated plots."""
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from paths import ROOT
from plot_style import paper_style

def figures(out,stationary_dir=None):
    paper_style()
    def save(fig,name):
        for ext in ("png","pdf"):
            fig.savefig(out/(name+"."+ext),dpi=180)
        plt.close(fig)
    ref=stationary_dir or ROOT/"reference_results"
    fig,axes=plt.subplots(2,2,figsize=(7,4.7),layout="constrained")
    for row,pose in zip(axes,["sky_obstacle","wall_ground"]):
        for ax,light in zip(row,["day","deep_night"]):
            ax.imshow(np.asarray(Image.open(ref/(pose+"_"+light+".png")).convert("RGB")),vmin=0,vmax=255)
            ax.set_title(pose.replace("_"," ")+" | "+light.replace("_"," "));ax.axis("off")
    save(fig,"fig2_stationary_views")
    fig,axes=plt.subplots(2,3,figsize=(9,4.6),layout="constrained")
    examples=ROOT/"config/paired_examples"
    for row,flight in zip(axes,["T1","V3"]):
        with np.load(examples/(flight+".npz")) as archive:
            depth=archive["gt_m"];counts=archive["signed_counts"]
            row[0].imshow(Image.open(examples/(flight+".png")))
            bound=max(1,np.percentile(np.abs(counts),99))
            from matplotlib.colors import LinearSegmentedColormap
            event_colors=LinearSegmentedColormap.from_list("polarity",["#1672ab","#fafafa","#d4510a"])
            row[1].imshow(counts,cmap=event_colors,vmin=-bound,vmax=bound)
            cmap=plt.get_cmap("viridis").copy();cmap.set_bad("gray")
            im=row[2].imshow(np.ma.masked_outside(depth,2,80),cmap=cmap,vmin=2,vmax=80)
            fig.colorbar(im,ax=row[2],label="Depth (m)",shrink=.6)
            for ax,title in zip(row,["RGB","50 ms signed events","GT planar depth"]):
                ax.set_title(flight+" | "+title);ax.axis("off")
    save(fig,"fig3_paired_examples")
    for names,stem,file in [(["R2_day_high","R2_deep_night_high"],"fig4_r2_depth","depth_comparison.png"),
                            (["R1_deep_night_high","R2_deep_night_high","R3_deep_night_high"],"fig5_night_trajectories","localization_overlay.png")]:
        fig,axes=plt.subplots(1,len(names),figsize=(6*len(names),4.6),layout="constrained")
        for ax,name in zip(axes,names):
            ax.imshow(Image.open(out/"conditions"/name/file));ax.set_title(name.replace("_"," "));ax.axis("off")
        save(fig,stem)

