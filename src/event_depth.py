import io
import sys
import numpy as np
from PIL import Image


WINDOW = 50_000_000

CONTRAST = 0.20

WEIGHTS = "E2DEPTH_si_grad_loss_mixed.pth.tar"

EVENT = np.dtype([("t","<i8"),("x","<u2"),("y","<u2"),("p","i1")])

srgb = np.arange(256,dtype=np.float32)/255

LINEAR = np.where(srgb<=0.04045,srgb/12.92,((srgb+0.055)/1.055)**2.4)

def png_rgb(blob):
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))

class EventCamera:
    def __init__(self):
        self.previous = None

    def update(self,rgb,t):
        linear = LINEAR[rgb]
        log = np.log(np.maximum(0.001,linear @ np.array([.2126,.7152,.0722],np.float64)))
        if self.previous is None:
            self.reference=log.copy()
            self.previous,self.time=log,t
            return np.empty(0,EVENT)
        if t<=self.time:
            raise ValueError("RGB time did not increase")
        diff=log-self.reference
        slope=log-self.previous
        count=np.where(diff*slope>0,np.floor(np.abs(diff)/CONTRAST+1e-12),0).astype(int)
        yy,xx=np.nonzero(count)
        counts=count[yy,xx]
        y,x=np.repeat(yy,counts),np.repeat(xx,counts)
        sign=np.sign(diff[y,x])
        ranks=np.arange(len(y))-np.repeat(np.cumsum(counts)-counts,counts)+1
        threshold=self.reference[y,x]+sign*CONTRAST*ranks
        frac=np.clip((threshold-self.previous[y,x])/slope[y,x],0,1)
        events=np.empty(len(y),EVENT)
        events["t"]=self.time+np.clip(np.rint(frac*(t-self.time)).astype(np.int64),1,t-self.time)
        events["x"],events["y"],events["p"]=x,y,sign
        self.reference+=np.sign(diff)*CONTRAST*count
        self.previous,self.time=log,t
        return events[np.argsort(events["t"],kind="stable")]

def voxel(events,end,h,w):
    start=end-WINDOW
    grid=np.zeros((5,h,w),np.float32)
    if not len(events):
        return grid
    assert events["t"].min()>start and events["t"].max()<=end
    # Match the authors' events_to_voxel_grid within each fixed-duration packet.
    span=max(1,int(events["t"][-1]-events["t"][0]))
    tau=np.clip((events["t"]-events["t"][0])*(4/span),0,4)
    left=tau.astype(int)
    frac=tau-left
    np.add.at(grid,(left,events["y"],events["x"]),events["p"]*(1-frac))
    right=left<4
    np.add.at(grid,(left[right]+1,events["y"][right],events["x"][right]),events["p"][right]*frac[right])
    mask=grid!=0
    if np.any(mask):
        std=grid[mask].std()
        if std>0:
            grid[mask]=(grid[mask]-grid[mask].mean())/std
    return grid

class E2Depth:
    def __init__(self,root):
        import torch
        repo=root/"rpg_e2depth"
        sys.path[:0]=[str(repo.resolve()),str((repo/"e2depth").resolve())]
        from model.model import E2VIDRecurrent
        ckpt=torch.load(root/WEIGHTS,map_location="cpu",weights_only=True)
        assert ckpt["arch"]=="E2VIDRecurrent"
        params=ckpt["config"]["model"]
        self.model=E2VIDRecurrent(params)
        self.model.load_state_dict(ckpt["state_dict"],strict=True)
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        self.meta=dict(arch=ckpt["arch"],model=params,device=self.device,torch=torch.__version__,
                       data_loader=ckpt["config"]["data_loader"],epoch=ckpt["epoch"])
        assert self.model.num_bins==5

    def forward_grid(self,grid,state=None):
        import torch
        h,w=grid.shape[-2:]
        assert h%(2**self.model.num_encoders)==w%(2**self.model.num_encoders)==0
        with torch.inference_mode():
            return self.model(torch.from_numpy(grid).to(self.device),state)

    @staticmethod
    def meters(q):
        import torch
        return (80*torch.exp(3.70378*(q[:,0]-1))).cpu().numpy()

    def predict(self,grid,state=None):
        q,state=self.forward_grid(grid,state)
        return self.meters(q),state
