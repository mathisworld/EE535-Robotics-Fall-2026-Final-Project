import re
from pathlib import Path
import numpy as np
from f1_depth_pf import read


def world(c, request, dest):
    path=Path(__file__).with_name("moon_world_ue.py").resolve().as_posix()
    out=dest.resolve().as_posix()
    cmd=f"py request={request!r}; output_file={out!r}; exec(open({path!r}).read())"
    assert c.simRunConsoleCommand(cmd)
    result=read(dest)
    if "error" in result: raise RuntimeError(result["error"])
    if request["mode"]!="inspect":
        actors={row["actor"]:row for row in result["actors"]}
        sky=next(info for info in actors["SkyShereBlueprint"]["components"] if "parent" in info)
        assert "M_Sky_Panning_Clouds2" in sky["parent"]
        for key,value in request["scalars"].items():
            actual=next(v for v in sky["scalar_parameter_values"] if f'"{key}"' in v)
            assert abs(float(re.search(r"parameter_value: ([-.\d]+)",actual)[1])-value)<1e-4
        for key,values in request["vectors"].items():
            actual=next(v for v in sky["vector_parameter_values"] if f'"{key}"' in v)
            rgb=[float(re.search(channel+r": ([-.\d]+)",actual)[1]) for channel in ("r","g","b")]
            assert np.allclose(rgb,values,atol=1e-5)
        for actor,key in [("LightSource","directional"),("SkyLight_1","ambient")]:
            assert abs(actors[actor]["components"][0]["intensity"]-request[key])<1e-4
    return result
