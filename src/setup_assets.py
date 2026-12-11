"""Check runtime prerequisites and verify each required asset before an expensive run."""
import platform
import sys
import zipfile
from paths import ROOT, config, airsim_root
from assets import fetch, prepare_models, repo
from native import library
from distribution import catalog

def setup(target):
    import torch
    print(platform.platform(),sys.version,torch.__version__,torch.version.cuda,flush=True)
    if not torch.cuda.is_available():raise RuntimeError("CUDA GPU unavailable")
    print(torch.cuda.get_device_name(),flush=True)
    library(ROOT/"outputs"/"setup"/"native")
    prepare_models()
    if target=="paper":
        path=fetch(catalog()["A01"])
        with zipfile.ZipFile(path) as archive:
            clocks=[n for n in archive.namelist() if n.endswith("/alignment.csv")]
            if len(clocks)!=12:raise ValueError(f"Expected 12 flight clocks, found {len(clocks)}")
        print("Evaluation inputs ready:",path,flush=True)
    else:
        from simulation import package
        package()
        repo("AirSim",airsim_root())

