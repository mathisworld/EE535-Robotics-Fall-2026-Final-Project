"""Audit evaluation clocks and observation provenance before inference."""
import numpy as np
from f1_depth_pf import read,records,CONFIG
from event_depth import EVENT,WINDOW
from depth_pairs import csv_rows
from collect_depth_split import commit_json

def check(root):
    raw=root/read(root/"captured.json")["take"]
    pairs=csv_rows(root/"alignment.csv")
    frames=list(records(raw/"frames.jsonl"))
    t=np.array([int(p["end_ns"]) for p in pairs],dtype=np.int64)
    if not len(t) or not np.all(np.diff(t)>0):raise ValueError("Invalid evaluation clock")
    events_path=root/"events.bin"
    if events_path.stat().st_size%EVENT.itemsize:raise ValueError("Truncated event stream")
    ev=np.memmap(events_path,dtype=EVENT,mode="r") if events_path.stat().st_size else np.empty(0,EVENT)
    if not np.all(ev["t"][1:]>=ev["t"][:-1]):raise ValueError("Unsorted event stream")
    a,b=np.searchsorted(ev["t"],np.stack([t-WINDOW,t]),side="right")
    ob=np.load(root/"observations.npy",mmap_mode="r")
    assert ob.shape[0]==len(t) and ob.shape[1]>=4 and ob.shape[2]==len(CONFIG["nominal_bearings_deg"])
    used=set()
    for k,p in enumerate(pairs):
        f=frames[int(p["source_frame"])]
        assert k==int(p["index"])
        assert t[k]==int(p["gt_ns"])==f["pose_ns"]==f["depth_ns"]==f["rgb_ns"]==f["right_ns"]
        assert t[k]-WINDOW==int(p["event_start_ns"])
        assert (a[k],b[k])==(int(p["event_begin"]),int(p["event_stop"]))
        assert int(p["on"])+int(p["off"])==b[k]-a[k]
        assert (raw/f["depth"]).is_file() and (root/"mono"/f"{k:04}.png").is_file()
        if np.isfinite(ob[k,2]).any():
            scan=int(p["lidar_scan_ns"])
            assert scan<=t[k] and scan not in used and p["lidar_reused"]=="False"
            used.add(scan)
    result=dict(score_times=len(t),first_end_ns=int(t[0]),last_end_ns=int(t[-1]),empty_event_windows=int((a==b).sum()),
                unique_observed_lidar_scans=len(used),gt_sync_max_error_ns=0)
    commit_json(root/"clock_check.json",result)
    return result

