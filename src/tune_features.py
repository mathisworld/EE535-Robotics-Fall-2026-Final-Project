import hashlib
import sys
from zipfile import ZipFile
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from paths import ASSETS
from event_depth import E2Depth, WEIGHTS, voxel
from finetune_e2depth import sha


def deterministic():
    torch.manual_seed(535)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(2)

class DepthModel:
    def __init__(self,out,name):
        self.name=name
        self.scale=1.
        if name=="E2DEPTH":
            self.net=E2Depth(ASSETS).model
            pred=self.net.unetrecurrent.pred
            assert pred.norm not in ("BN","IN") and pred.activation is None
            self.head=pred.conv2d
            self.pad=0
            self.origin={"official":str((ASSETS/WEIGHTS).resolve()),"sha256":sha(ASSETS/WEIGHTS)}
            assert self.origin["sha256"]=="a7903ab68391d8a6d6b87e27e3981336f560260ad190c2d815dae82684c9ed9f"
        else:
            assert name=="Monodepth2"
            repo=out/"monodepth2"
            sys.path.insert(0,str(repo.resolve()))
            from networks import ResnetEncoder,DepthDecoder
            enc=ResnetEncoder(18,False)
            dec=DepthDecoder(enc.num_ch_enc)
            archive=out/"mono_640x192.zip"
            assert hashlib.md5(archive.read_bytes()).hexdigest()=="a964b8356e08a02d009609d9e3928f7c"
            with ZipFile(archive) as z:
                import io
                def weights(name):
                    return torch.load(io.BytesIO(z.read(name)),map_location="cpu",weights_only=True)
                payload=weights("encoder.pth")
                enc.load_state_dict({k:payload[k] for k in enc.state_dict()},strict=True)
                dec.load_state_dict(weights("depth.pth"),strict=True)
            self.net=nn.ModuleDict({"encoder":enc,"decoder":dec}).cuda()
            self.head=dec.convs[("dispconv",0)].conv
            self.pad=8
            self.origin={"official":"https://storage.googleapis.com/niantic-lon-static/research/monodepth2/mono_640x192.zip",
                         "sha256":sha(archive),"archive":str(archive.resolve()),"official_input_hw":[payload["height"],payload["width"]],
                         "adapted_input_hw":[160,256],"crop":"reflect pad 8 rows top/bottom, recover original field of view"}
        self.net.eval().requires_grad_(False)
        self.head.requires_grad_(True)

    def forward(self,data,state):
        if self.name=="E2DEPTH":
            return self.net(data,state)
        features=self.net["encoder"](F.pad(data,(0,0,self.pad,self.pad),mode="reflect"))
        return self.net["decoder"](features)[("disp",0)][:,:,8:-8,:],None

    def metric(self,q):
        if self.name=="E2DEPTH":
            return 80*torch.exp(3.70378*(q-1))
        return self.scale/(.01+9.99*q)

    def cached_prediction(self,features):
        q=self.head(features).sigmoid()
        if self.pad:
            q=q[:,:,self.pad:-self.pad,:]
        return self.metric(q)

def raw_sequence(name,source):
    raw,event_path,pairs=source
    stream=np.load(event_path,mmap_mode="r") if name=="E2DEPTH" else None
    for p in pairs:
        if stream is not None:
            x=voxel(stream[int(p["event_begin"]):int(p["event_stop"])],int(p["end_ns"]),144,256)
        else:
            with Image.open(raw/p["rgb"]) as im:
                x=np.array(im.convert("RGB"),dtype=np.float32).transpose(2,0,1).copy()/255
        yield p,torch.from_numpy(x[None]).cuda()
