import ctypes as ct
import subprocess
import numpy as np
from bright_samples import motion_inputs
from paths import MAP, DATA, SRC
from depth_pairs import csv_rows
from f1_depth_pf import CONFIG, RayMap, read, records, run_filter
from split_baseline import ray_geometry


TRAIN=[f"T{i}" for i in range(1,31)]

VAL=[f"V{i}" for i in range(1,7)]

def sources():
    plan=read(DATA/"training_plan.json")
    assert plan["max_epochs_per_model"]==60
    source={}
    for r in csv_rows(DATA/"split_manifest.csv"):
        n=r["id"]
        assert n not in source and n in TRAIN+VAL and r["split"]==("train" if n in TRAIN else "val") and r["lighting"]=="bright"
        pairs=csv_rows(DATA/r["pairs_relative"])
        t=[int(p["end_ns"]) for p in pairs]
        assert np.all(np.diff(t)>0) and int(r["pairs"])==len(pairs)
        assert all(int(p["gt_ns"])==int(p["rgb_ns"])==int(p["start_ns"])+50_000_000==ti for p,ti in zip(pairs,t))
        source[n]=(DATA/r["raw_relative"],DATA/r["events_relative"],pairs)
    assert set(source)==set(TRAIN+VAL)
    return source

class FastMap:
    def __init__(self,out):
        from native import library
        dll=library(out)
        self.dll=ct.CDLL(str(dll.resolve()))
        arr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
        self.dll.setup.argtypes=[arr,ct.c_int]
        self.dll.cast.argtypes=[arr,arr,arr,ct.c_int,ct.c_int,ct.c_double,arr]
        reference=RayMap(read(MAP)["objects"],CONFIG["max_range_m"])
        edges=np.ascontiguousarray(np.column_stack((reference.a,reference.b-reference.a)))
        self.dll.setup(edges,len(edges))
        rng=np.random.default_rng(78)
        states=rng.uniform([-35,-36,-np.pi],[44,51,np.pi],(210,3))
        angles=np.deg2rad(CONFIG["nominal_bearings_deg"])
        mount=[.46,0,0]
        np.testing.assert_allclose(self.predict(states,angles,mount)[1],reference.predict(states,angles,mount)[1],atol=1e-10,rtol=1e-12)

    def predict(self,states,bearings,mount):
        c,s=np.cos(states[:,2]),np.sin(states[:,2])
        origins=np.ascontiguousarray(states[:,:2]+np.column_stack((c*mount[0]-s*mount[1],s*mount[0]+c*mount[1])))
        a=states[:,2,None]+bearings
        result=np.empty(a.shape)
        self.dll.cast(origins,np.cos(a),np.sin(a),len(states),len(bearings),CONFIG["max_range_m"],result)
        return origins,result

def inputs(raw,pairs,waypoints):
    t=np.array([int(p["end_ns"]) for p in pairs],np.int64)
    fields=("action","sim_ns","vx_m_s","vy_m_s","yaw_deg","duration_s")
    commands=[{k:c[k] for k in fields} for c in records(raw/"commands.jsonl") if c["action"]=="moveByVelocityZ"]
    yaw0=commands[0]["yaw_deg"]
    xy,dyaw=motion_inputs(commands,t,yaw0)
    m=np.column_stack((xy,np.deg2rad(dyaw)))
    initial=np.r_[waypoints[0],np.deg2rad(yaw0)]+m[0]
    _,bearing,u,v,factors=ray_geometry(raw)
    return dict(t=t,initial=initial,steps=np.diff(m,axis=0),bearings=np.deg2rad(bearing),mount=read(raw/"camera.json")["translation_body_m"],u=u,v=v,factors=factors)

def trajectory(raymap,i,axial):
    distances=axial*i["factors"]
    obs=np.where(np.isfinite(axial)&(axial>0)&(axial<65504)&(distances<=50),distances,np.nan)
    motion,est,_,_=run_filter(raymap,i["t"],obs,i["bearings"],i["mount"],i["initial"],i["steps"],CONFIG)
    return motion,est

def rmse(xy,gt):
    return float(np.mean(np.sum((xy[:,:2]-gt[:,:2])**2,axis=1))**.5)
