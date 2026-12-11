"""Build the distributable evaluation inputs from the private acquisition index."""
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

def build(source_index, dest):
    config = Path(__file__).resolve().parents[1] / "config"
    rows = list(csv.DictReader(source_index.open(encoding="utf-8-sig")))
    selected = [r for r in rows if r["light"] in ("day", "deep_night")]
    expected = {f"R{i}_{light}_{speed}" for i in (1,2,3) for light in ("day","deep_night") for speed in ("low","high")}
    assert len(selected)==12 and {r["condition"] for r in selected}==expected
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".partial")
    with ZipFile(tmp,"w",ZIP_DEFLATED,compresslevel=3,allowZip64=True) as archive:
        for name in ("map.json","camera.json","pf.json","airsim_settings.json","meter_conversion.json","routes.json"):
            archive.write(config/name,"config/"+name)
        for row in selected:
            src,raw=Path(row["root"]),Path(row["take"])
            name=row["condition"]
            meta=json.loads((src/"captured.json").read_bytes())
            assert raw.name==meta["take"]
            def add(file,rel):
                archive.write(file,name+"/"+rel)
            for file in ("captured.json","alignment.csv","events.bin","observations.npy"):
                add(src/file,file)
            for file in ("camera.json","stereo.json","phases.json","commands.jsonl"):
                add(raw/file,raw.name+"/"+file)
            waypoints=json.loads((raw/"waypoints.json").read_bytes())
            waypoints.pop("replay_source",None)
            archive.writestr(f"{name}/{raw.name}/waypoints.json",json.dumps(waypoints))
            with (raw/"frames.jsonl").open() as stream:
                frames=[{k:d[k] for k in ("pose_ns","vehicle","phase","evaluate","depth","rgb_ns","depth_ns","right_ns","lidar_ns")} for d in map(json.loads,stream)]
            archive.writestr(f"{name}/{raw.name}/frames.jsonl","".join(json.dumps(f)+"\n" for f in frames))
            with (src/"alignment.csv").open() as f:
                pairs=list(csv.DictReader(f))
            for p in pairs:
                frame=frames[int(p["source_frame"])]
                assert frame["depth_ns"]==int(p["end_ns"])
                png=f"mono/{int(p['index']):04}.png"
                add(src/png,png)
                add(raw/frame["depth"],raw.name+"/"+frame["depth"])
            print(name,len(pairs),flush=True)
    tmp.replace(dest)
    h=hashlib.sha256()
    with dest.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    info={"filename":dest.name,"path":"downloads/"+dest.name,"bytes":dest.stat().st_size,"sha256":h.hexdigest(),"url":""}
    print(json.dumps(info),flush=True)
    manifest=config/"external_assets.json"
    assets=json.loads(manifest.read_text())
    assets["A01"].update(info)
    manifest.write_text(json.dumps(assets,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("flight_sources",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.flight_sources,args.output)
