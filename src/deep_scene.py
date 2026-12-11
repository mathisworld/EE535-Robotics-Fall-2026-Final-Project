from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from paths import OPT, PRESETS
from blocks_map import rotation
from smoke import pose
from collect_depth_split import commit_json
from depth_pairs import save_rows
from f1_depth_pf import read
from final_score import mono_input
from final_sensors import LUMA, image


def paired(fig,p):
    fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight')
    fig.savefig(p.with_suffix('.png'),dpi=145,bbox_inches='tight')
    plt.close(fig)

def masks_for(d,cam):
    v,u=np.mgrid[:144,:256]
    optical=np.stack([np.ones_like(u),(u-127.5)/128,(v-71.5)/128],axis=-1)
    xyz=(optical@rotation(cam['quat_xyzw']).T)*d[:,:,None]+cam['xyz_m']
    return dict(sky=(v<61)&(d>500),surface=(d>=2)&(d<=80)&(xyz[:,:,2]<.15),ground=(d>=2)&(d<=80)&(xyz[:,:,2]>.32)&(v>75))

def measure(a,c,folder,cfg,apply_scene):
    folder.mkdir()
    req=[a.ImageRequest('front_center',0,False,True),a.ImageRequest('front_center',1,True,False)]
    stats=[]
    for name,xy,heading,pitch in [('sky_obstacle',(20,4),69.,0.),('wall_ground',(20,13),26.,-8.)]:
        target=a.Pose(a.Vector3r(*xy,-2),a.to_quaternion(np.deg2rad(pitch),0,np.deg2rad(heading)))
        c.simPause(True)
        c.simSetVehiclePose(target,True,**OPT)
        c.simContinueForTime(.012)
        figs=[plt.subplots(2,2,figsize=(11,4.6),layout='constrained') for _ in range(2)]
        base=None
        poses={}
        for j,(light,preset) in enumerate([('day',PRESETS['day']),('deep_night',cfg)]):
            apply_scene(c,preset,folder/f'{name}_{light}_readback.json')
            for _ in range(7): im,d=c.simGetImages(req,**OPT)
            stem=folder/f'{name}_{light}'
            stem.with_suffix('.png').write_bytes(im.image_data_uint8)
            rgb=image(stem.with_suffix('.png'))
            net=mono_input(stem.with_suffix('.png'))
            loaded=np.rint(net.transpose(1,2,0)*255).astype('uint8')
            assert np.array_equal(loaded,rgb)
            Image.fromarray(loaded).save(folder/f'{name}_{light}_loader.png')
            gt=np.array(d.image_data_float,np.float32).reshape(144,256)
            np.save(folder/f'{name}_{light}_depth.npy',gt)
            cam=pose(im.camera_position,im.camera_orientation)
            poses[light]=dict(pose=cam,sim_ns=im.time_stamp)
            if base is None: base=gt; masks=masks_for(gt,cam)
            else: assert np.allclose(gt,base,atol=.05) and poses[light]==poses['day']
            overlay=rgb.copy()
            for (reg,mask),color in zip(masks.items(),[(75,180,250),(255,125,60),(80,240,80)]):
                vals=(rgb@LUMA)[mask]
                assert len(vals)>0
                Image.fromarray(mask.astype('uint8')*255).save(folder/f'{name}_{reg}_mask.png')
                overlay[mask]=rgb[mask]*.55+np.array(color)*.45
                q=np.percentile(vals,[10,50,90])
                stats.append(dict(view=name,light=light,region=reg,pixels=len(vals),p10=q[0],median=q[1],p90=q[2],black_fraction=np.mean(vals==0),le10_fraction=np.mean(vals<=10),sim_ns=im.time_stamp))
            for (fig,axs),pic in zip(figs,[rgb,loaded]):
                axs[0,j].imshow(pic,vmin=0,vmax=255);axs[0,j].set_title(light)
                axs[1,j].imshow(overlay,vmin=0,vmax=255)
                for ax in axs[:,j]: ax.axis('off')
        commit_json(folder/f'{name}_poses.json',poses)
        for (fig,axs),kind in zip(figs,['camera','loader']):
            fig.suptitle(f'{name} | {kind} RGB; sky / surface / ground masks')
            paired(fig,folder/f'{name}_{kind}_comparison')
    save_rows(folder/'brightness.csv',stats)
    rows=[r for r in stats if r['light']=='deep_night']
    limits=PRESETS['targets']
    passed=all(limits[r['region']][0]<=r['median']<=limits[r['region']][1] for r in rows)
    daylight={(r['view'],r['region']):r['median'] for r in stats if r['light']=='day'}
    darker=all(r['median']<daylight[(r['view'],r['region'])] for r in rows)
    passed=passed and darker
    commit_json(folder/'trial.json',dict(preset=cfg,passed=bool(passed),targets=limits,paired_day_brighter=bool(darker)))
    print(folder.name,[(r['view'],r['region'],round(r['median'],2)) for r in rows],passed,flush=True)
    return passed,rows
