import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from f1_depth_pf import read,records
from final_sensors import image
from depth_pairs import csv_rows
from paths import MAP
from deep_scene import paired

METHODS=['Command','GT depth','LiDAR','Stereo','Monodepth2','E2DEPTH']

LABELS=['Ground-truth pose','Command only','GT-depth PF','LiDAR PF','Stereo PF','Monodepth2 PF','E2DEPTH PF']

COL=['#111111','#a45608','#009688','#125fa4','#a60067','#b83427','#5346a2']

STY=['-','--','-.',':',(0,(6,2,1,2)),(0,(3,1)),(0,(9,2))]

def xyrows(rows):return np.array([[float(r['x_m']),float(r['y_m'])] for r in rows])

def limits(arrays):
    allxy=np.concatenate(arrays,axis=0)
    mn=allxy.min(0)-3;mx=allxy.max(0)+3
    return [mn[1],mx[1],mn[0],mx[0]]

def base(ax,shapes,lim):
    ax.add_collection(PolyCollection([p[:,::-1] for p in shapes],facecolors='#d8dce1',edgecolors='#68717a',linewidths=.5))
    ax.axis(lim);ax.set_aspect('equal',adjustable='box')
    ax.set_xlabel('East (m)');ax.set_ylabel('North (m)')
    ax.grid(color='#c4c8cb',alpha=.36,linewidth=.4)

def qualitative(src):
    tags_=dict(condition=src.name)
    root=src
    gtrows=csv_rows(src/'gt_trajectory.csv')
    allgt=xyrows(gtrows)
    g=xyrows([row for row in gtrows if int(row['evaluation'])])
    rr=[csv_rows(src/(m.replace(' ','_')+'_trajectory.csv')) for m in METHODS]
    traj=[xyrows(rows) for rows in rr]
    shapes=[np.array(o["xy"]) for o in read(MAP)["objects"]];lim=limits(shapes+[allgt,g,*traj])
    fig,ax=plt.subplots(figsize=(9,7),layout='constrained')
    def line(ax,xy,k):
        ax.plot(xy[:,1],xy[:,0],color=COL[k],ls=STY[k],lw=2.5 if k==0 else 1.45,label=LABELS[k])
    base(ax,shapes,lim)
    for i,xy in enumerate([g,*traj]):line(ax,xy,i)
    ax.set_title(tags_['condition'].replace('_',' ')+' | evaluation trajectories')
    ax.legend(fontsize=9,ncols=2)
    assert ax.get_legend_handles_labels()[1]==LABELS
    paired(fig,root/'localization_overlay')
    fig,axs=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    for k,(ax,xy) in enumerate(zip(axs.flat,traj),1):
        base(ax,shapes,lim);line(ax,g,0);line(ax,xy,k)
        ax.set_title(LABELS[k]);ax.legend(loc='upper right',fontsize=8)
    fig.suptitle(tags_['condition'].replace('_',' ')+' | matched map limits')
    paired(fig,root/'localization_six_panels')
    fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
    times0=[int(p['sensor_ns']) for p in rr[0]]
    clock=(np.array(times0)-times0[0])*1e-9
    for k,rows in enumerate(rr,1):
        assert times0==[int(p['sensor_ns']) for p in rows]
        ax.plot(clock,[float(p['planar_error_m']) for p in rows],color=COL[k],ls=STY[k],label=LABELS[k])
    ax.set(xlabel='Evaluation time (s)',ylabel='Planar position error (m)',title=tags_['condition'].replace('_',' '));ax.legend(ncols=3)
    paired(fig,root/'localization_error_time')
    from collect_depth_split import commit_json
    commit_json(root/'figure_check.json',dict(**tags_,gt_source=str(src/'gt_trajectory.csv'),trajectories=7,legend=LABELS,panel_count=6,map_limits=lim,scored_times=len(clock)))

def depth_figure(src,epochs):
    raw=src/read(src/"captured.json")["take"];pairs=csv_rows(src/"alignment.csv");k=len(pairs)//2
    f=list(records(raw/"frames.jsonl"))[int(pairs[k]["source_frame"])]
    d=src
    fig,ax=plt.subplots(2,3,figsize=(9,4.6),layout='constrained')
    ax[0,0].imshow(image(src/'mono'/f'{k:04}.png'),vmin=0,vmax=255);ax[0,0].set_title('Integrated RGB')
    for a,z,lab in zip([ax[1,0],ax[0,1],ax[0,2],ax[1,1],ax[1,2]],
        [np.load(raw/f['depth']),np.load(d/'Monodepth2_epoch0.npy',mmap_mode='r')[k],np.load(src/'Monodepth2_depth.npy',mmap_mode='r')[k],
         np.load(d/'E2DEPTH_epoch0.npy',mmap_mode='r')[k],np.load(src/'E2DEPTH_depth.npy',mmap_mode='r')[k]],['GT DepthPlanar','RGB epoch 0','RGB epoch '+str(epochs['Monodepth2']),'Event epoch 0','Event epoch '+str(epochs['E2DEPTH'])]):
        bar=a.imshow(np.ma.masked_where(~np.isfinite(z)|(z<=0)|(z>=65504),z),cmap='viridis',norm=Normalize(2,80));a.set_title(lab)
    for a in ax.flat:a.axis('off')
    fig.colorbar(bar,ax=ax.ravel().tolist(),label='Axial depth (m)',shrink=.8)
    fig.suptitle(f'{src.name} | alignment index {k}')
    paired(fig,src/'depth_comparison')
