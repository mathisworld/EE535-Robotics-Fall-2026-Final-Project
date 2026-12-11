import csv
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))

def save_rows(path,rows):
    pending=path.with_suffix(path.suffix+".tmp")
    with pending.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)

def mask(d):
    return np.isfinite(d)&(d>=2)&(d<=80)

def preview(folder,r,events,flight_label=None):
    g=np.load(folder/r["gt"])
    rgb=np.asarray(Image.open(folder/r["rgb"]).convert("RGB"))
    q=events[int(r["event_begin"]):int(r["event_stop"])]
    colors=np.full_like(rgb,26)
    for p,c in [(1,(244,101,61)),(-1,(57,169,234))]:
        e=q[q["p"]==p]
        colors[e["y"],e["x"]]=c
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),layout="constrained")
    axes[0].imshow(rgb)
    axes[1].imshow(colors)
    cmap=plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgrey")
    pic=axes[2].imshow(np.ma.array(g,mask=~mask(g)),vmin=2,vmax=80,cmap=cmap)
    fig.colorbar(pic,ax=axes[2],label="m")
    for ax,title in zip(axes,["Front RGB","50 ms events | ON red, OFF blue","GT axial depth | grey outside 2–80 m"]):
        ax.set_title(title,fontsize=10)
        ax.set_axis_off()
    fig.suptitle(f"{flight_label or folder.parent.name}  ·  window {r['index']}  ·  GT minus window end {r['delta_ns']/1e6:.3f} ms")
    fig.savefig(folder/"sample.png",dpi=160)
    plt.close(fig)
