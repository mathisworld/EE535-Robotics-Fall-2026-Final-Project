import numpy as np
from PIL import Image
from collect_depth_split import commit_json
from event_depth import voxel
from finetune_e2depth import sha
from paths import DATA
from tune_pf import TRAIN, VAL, sources


MODELS=("E2DEPTH","Monodepth2")

def prepare(out):
    src=sources()
    for n in TRAIN+VAL:
        folder=out/"inputs"/n
        folder.mkdir(exist_ok=True,parents=True)
        if (folder/"ready.json").exists():
            continue
        raw,evpath,rows=src[n]
        events=np.load(evpath,mmap_mode="r")
        def allocate(name,dtype,*shape):
            return np.lib.format.open_memmap(folder/(name+".npy"),mode="w+",dtype=dtype,shape=(len(rows),*shape))
        e=allocate("events","float32",5,144,256)
        rgb=allocate("rgb","uint8",144,256,3)
        gt=allocate("gt","float32",144,256)
        for j,p in enumerate(rows):
            a,b=map(int,(p["event_begin"],p["event_stop"]))
            e[j]=voxel(events[a:b],int(p["end_ns"]),144,256)
            with Image.open(raw/p["rgb"]) as im:
                rgb[j]=np.asarray(im.convert("RGB"))
            gt[j]=np.load(raw/p["gt"])
        for arr in (e,rgb,gt): arr.flush()
        del e,rgb,gt
        commit_json(folder/"ready.json",dict(route=n,samples=len(rows),pairs_sha256=sha(DATA/"common"/n/"pairs.csv")))
        print("sensor inputs",n,len(rows),flush=True)
