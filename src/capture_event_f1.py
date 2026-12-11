import json


def preroll(path,c,req,opts,step):
    folder=path/"preroll"
    folder.mkdir()
    with (folder/"frames.jsonl").open("x") as f:
        first=None
        for i in range(150):
            rgb,=c.simGetImages(req[:1],**opts)
            if first is None:
                first=rgb.time_stamp
            name=f"preroll/{i:04}.png"
            (path/name).write_bytes(rgb.image_data_uint8)
            f.write(json.dumps(dict(rgb=name,rgb_ns=rgb.time_stamp))+"\n")
            c.simContinueForTime(step)
            if rgb.time_stamp-first>=250_000_000:
                return
    raise RuntimeError("Preroll did not advance")
