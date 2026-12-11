"""Layout shared by both entry points; importing this module never contacts a simulator."""
import json
import os
from pathlib import Path
SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
CONFIG_DIR = ROOT / "config"
ASSETS = ROOT / "assets"
DATA = ROOT / "outputs" / "training"
MAP = CONFIG_DIR / "map.json"
PORT = 41471
OPT = {"vehicle_name":"Drone1"}
SPEED = {"low":1., "high":3.}
def config(name):
    return json.loads((CONFIG_DIR/name).read_text(encoding="utf-8"))
SCALES = config("meter_conversion.json")
PRESETS = config("illumination.json")
def airsim_root():
    return Path(os.environ.get("AIRSIM_ROOT",ASSETS/"AirSim")).resolve()

