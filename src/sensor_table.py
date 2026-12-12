"""Measure fixed captures and describe the sensor and split settings used in the paper."""
import numpy as np
from PIL import Image
from depth_pairs import save_rows,csv_rows
from event_depth import WINDOW,voxel,EVENT
from final_sensors import LUMA
from paths import ROOT,config

def measure(out,stationary_dir=None):
    lidar=config("airsim_settings.json")["Vehicles"]["Drone1"]["Sensors"]["FrontLidar"]
    cams=config("airsim_settings.json")["Vehicles"]["Drone1"]["Cameras"]
    exposures={}
    for name in config("flight_provenance.json"):
        light="day" if "_day_" in name else "deep_night"
        exposures.setdefault(light,set()).add(config("commands/"+name+".json")["exposure_ns"]/1e6)
    assert all(len(values)==1 for values in exposures.values())
    day=next(iter(exposures["day"]));night=next(iter(exposures["deep_night"]))
    baseline=abs(cams["stereo_right"]["Y"]-cams["front_center"]["Y"])
    nbin=voxel(np.zeros(0,dtype=EVENT),WINDOW,144,256).shape[0]
    table=[dict(source="Monocular RGB",capture="Forward camera",sampling=f"{day:g}/{night:g} ms",range_source="Monodepth2 depth"),
           dict(source="Events",capture="Same forward view",sampling=f"{WINDOW/1e6:g} ms, {nbin} bins",range_source="E2DEPTH depth"),
           dict(source="Stereo",capture=f"Rectified pair, {baseline:g} m",sampling=f"{day:g}/{night:g} ms",range_source="Left-right disparity"),
           dict(source="LiDAR",capture=f"{lidar['NumberOfChannels']} layers, {lidar['Range']} m",sampling=f"{lidar['RotationsPerSecond']} rev/s",range_source="Central scan layer"),
           dict(source="GT depth",capture="Forward camera",sampling="At aligned RGB timestamp",range_source=config("camera.json")["depth_type"])]
    save_rows(out/"table_i_sensors.csv",table)
    ref=stationary_dir or ROOT/"reference_results"; measured=[]
    masks=stationary_dir or ROOT/"config/static_masks"
    for pose in ("sky_obstacle","wall_ground"):
        for light in ("day","deep_night"):
            im=np.asarray(Image.open(ref/(pose+"_"+light+".png")).convert("RGB"))
            for region in ("sky","surface","ground"):
                mask=np.asarray(Image.open(masks/(pose+"_"+region+"_mask.png")))>0
                vals=(im@LUMA)[mask]
                measured.append(dict(view=pose,light=light,region=region,pixels=vals.size,median=float(np.median(vals)),
                                     p10=np.percentile(vals,10),p90=np.percentile(vals,90)))
    save_rows(out/"static_lighting_measurements.csv",measured)
    receipt=ref/("brightness.csv" if stationary_dir else "lighting_static_accepted.csv")
    expected={(x["view"],x["light"],x["region"]):float(x["median"]) for x in csv_rows(receipt)}
    for x in measured:
        if abs(expected[x["view"],x["light"],x["region"]]-x["median"])>1.e-8:raise ValueError(x)
    return [("RGB","day_exposure_ms","48",day),("RGB","night_exposure_ms","84",night),
            ("Events","window_ms","50",WINDOW/1e6),("Events","bins","5",nbin),("Stereo","baseline_m","0.60",baseline),
            ("LiDAR","channels","3",lidar["NumberOfChannels"]),("LiDAR","range_m","80",lidar["Range"]),
            ("LiDAR","rotations_per_second","10",lidar["RotationsPerSecond"])]

