import json
from pathlib import Path
import numpy as np


CONFIG = {
    "seed": 535, "particles": 1200, "initial_xy_half_width_m": 1.5,
    "initial_yaw_half_width_deg": 10.0, "motion_xy_std_m_per_sqrt_s": 0.20,
    "motion_yaw_std_deg_per_sqrt_s": 0.9, "range_sigma_m": 0.35,
    "outlier_fraction": 0.04, "resample_ess_fraction": 0.5, "max_range_m": 50.0,
    "nominal_bearings_deg": [-35,-20,-10,0,10,20,35],
    "attitude": "level body approximation; no measured roll/pitch",
}

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)

def wrap(angle):
    return (angle+np.pi)%(2*np.pi)-np.pi

class RayMap:
    def __init__(self,objects,max_range):
        polygons=[np.asarray(o["xy"],float) for o in objects]
        self.a=np.concatenate(polygons)
        self.b=np.concatenate([np.roll(p,-1,axis=0) for p in polygons])
        self.lo=np.minimum(self.a,self.b)
        self.hi=np.maximum(self.a,self.b)
        self.max_range=max_range

    def predict(self,states,bearings,mount):
        yaw=states[:,2]
        c,s=np.cos(yaw),np.sin(yaw)
        origins=states[:,:2]+np.column_stack([c*mount[0]-s*mount[1],s*mount[0]+c*mount[1]])
        result=np.full((len(states),len(bearings)),np.inf)
        lo,hi=origins.min(0),origins.max(0)
        for j,angle in enumerate(bearings):
            dx,dy=np.cos(yaw+angle)[:,None],np.sin(yaw+angle)[:,None]
            ends=origins+self.max_range*np.column_stack([dx[:,0],dy[:,0]])
            keep=np.all((self.hi>=np.minimum(lo,ends.min(0)))&(self.lo<=np.maximum(hi,ends.max(0))),axis=1)
            if not keep.any():
                continue
            a=self.a[keep]
            ex,ey=(self.b[keep]-a).T
            ax=a[:,0]-origins[:,0,None]
            ay=a[:,1]-origins[:,1,None]
            den=dx*ey-dy*ex
            ok=np.abs(den)>1e-10
            den=np.where(ok,den,1.)
            distance=(ax*ey-ay*ex)/den
            fraction=(ax*dy-ay*dx)/den
            ok &= (distance>0)&(distance<=self.max_range)&(fraction>=0)&(fraction<=1)
            result[:,j]=np.min(np.where(ok,distance,np.inf),axis=1)
        return origins,result

def log_likelihood(predicted,measured,config):
    sigma=config["range_sigma_m"]
    epsilon=config["outlier_fraction"]
    gaussian=np.exp(-0.5*((predicted-measured)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    return np.log((1-epsilon)*gaussian+epsilon/config["max_range_m"]).sum(axis=1)

def estimate(states,w):
    xy=w@states[:,:2]
    yaw=np.arctan2(w@np.sin(states[:,2]),w@np.cos(states[:,2]))
    return np.r_[xy,yaw]

def run_filter(ray_map,t,measured,bearings,mount,initial,steps,config):
    rng=np.random.default_rng(config["seed"])
    n=config["particles"]
    widths=np.array([config["initial_xy_half_width_m"]]*2+[np.deg2rad(config["initial_yaw_half_width_deg"])])
    # Symmetric pairs give the baseline and the PF the exact same prior mean.
    offsets=rng.uniform(-widths,widths,(n//2,3))
    states=initial+np.vstack([offsets,-offsets,np.zeros((n%2,3))])
    states[:,2]=wrap(states[:,2])
    w=np.full(n,1/n)
    baseline=estimate(states,w)+np.vstack([np.zeros(3),np.cumsum(steps,axis=0)])
    noise=np.array([config["motion_xy_std_m_per_sqrt_s"]]*2+[np.deg2rad(config["motion_yaw_std_deg_per_sqrt_s"])])
    posterior,diagnostics=[],[]
    snapshots={"prior":(states.copy(),w.copy())}
    for i,obs in enumerate(measured):
        if i:
            dt=(t[i]-t[i-1])*1e-9
            states+=steps[i-1]+rng.normal(size=states.shape)*noise*np.sqrt(dt)
            states[:,2]=wrap(states[:,2])
        valid=np.isfinite(obs)
        if valid.any():
            _,pred=ray_map.predict(states,bearings[valid],mount)
            with np.errstate(divide="ignore"):
                logw=np.log(w)+log_likelihood(pred,obs[valid],config)
            finite=np.isfinite(logw)
            if finite.any():
                scaled=np.where(finite,np.exp(logw-np.max(logw[finite])),0.)
                w=scaled/scaled.sum()
            # If all weights are invalid retain the pre-update weights.
        posterior.append(estimate(states,w))
        ess=1/(w@w)
        resample=bool(valid.any() and ess<n*config["resample_ess_fraction"])
        diagnostics.append((int(valid.sum()),ess,resample))
        if i in (0,66,len(t)-1):
            snapshots[str(i)]=(states.copy(),w.copy())
        if resample:
            cumulative=np.cumsum(w)
            cumulative[-1]=1
            indexes=np.searchsorted(cumulative,(rng.random()+np.arange(n))/n,side="right")
            states=states[indexes]
            w=np.full(n,1/n)
    return baseline,np.array(posterior),diagnostics,snapshots
