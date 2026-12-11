import numpy as np
from f1_depth_pf import read
from f1_depth_pf import CONFIG

def ray_geometry(folder):
    cfg=CONFIG
    cam=read(folder/"camera.json")
    nominal=np.array(cfg["nominal_bearings_deg"])
    assert cfg["max_range_m"]==50 and cam["depth_type"]=="DepthPlanar"
    u=np.rint(cam["cx"]+cam["fx"]*np.tan(np.deg2rad(nominal))).astype(int)
    v=int(np.rint(cam["cy"]))
    optical=np.stack((np.ones(len(u)),(u-cam["cx"])/cam["fx"],np.full(len(u),(v-cam["cy"])/cam["fy"])),axis=1)
    body=optical@np.array(cam["camera_to_body_rotation"]).T
    factors=np.linalg.norm(body[:,:2],axis=1)
    bearing=np.rad2deg(np.arctan2(body[:,1],body[:,0]))
    return nominal,bearing,u,v,factors
