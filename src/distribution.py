"""Install the integrity-checked assets declared in config/external_assets.json."""
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import zipfile
from assets import fetch
from paths import ROOT, config

def catalog():
    return config("external_assets.json")

def weights():
    entries = {}
    for asset in catalog().values():
        if "model" in asset:
            entries.setdefault(asset["model"], {})[asset["state"]] = asset
    return entries

def unpack_flight(z, name, out, sha):
    folder = out/"conditions"/name
    marker = folder/"inputs_verified.json"
    if marker.is_file():
        if json.loads(marker.read_text())["bundle_sha256"] != sha:
            raise ValueError(f"Different evaluation bundle at {folder}. Use a fresh output folder.")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for item in z.infolist():
        if not item.filename.startswith(name+"/"):
            continue
        target = (folder.parent/item.filename).resolve()
        if folder.resolve() not in target.parents:
            raise ValueError(f"Invalid archive member {item.filename}")
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(item) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    if not (folder/"alignment.csv").is_file():
        raise ValueError(f"No flight clock in {folder}")
    with tempfile.NamedTemporaryFile("w", delete=False, dir=folder) as receipt:
        json.dump({"bundle_sha256": sha}, receipt)
    os.replace(receipt.name, marker)
    return folder

def install_world(platform=None):
    platform = platform or ("Win64" if os.name=="nt" else "Linux")
    entry = next(a for a in catalog().values() if a["platform"] == platform)
    if not entry["sha256"] or not entry["bytes"]:
        raise FileNotFoundError(f"{entry['id']} {platform}: a cooked and validated package is pending. See README.md.")
    archive = fetch(entry)
    base = ROOT/entry["extracted_directory"]
    launcher = Path(entry["launcher"])
    binary = launcher.parent/entry["binary"]
    if not base.is_dir():
        base.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base.parent) as tmp:
            staging = Path(tmp)/"world"
            staging.mkdir()
            if entry["extraction"] == "tar.gz":
                with tarfile.open(archive, "r:gz") as tar:
                    tar.extractall(staging, filter="data")
            else:
                with zipfile.ZipFile(archive) as z:
                    for item in z.infolist():
                        if staging not in (staging/item.filename).resolve().parents:
                            raise ValueError(item.filename)
                        z.extract(item, staging)
            if not all((staging/file).is_file() for file in (launcher, binary, launcher.parent/"EE535/airsim_settings.json")):
                raise ValueError(f"Packaged launcher, binary or settings missing from {archive.name}")
            (staging/"archive.sha256").write_text(entry["sha256"],encoding="ascii")
            try:
                staging.rename(base)
            except FileExistsError:
                pass
    if (base/"archive.sha256").read_text(encoding="ascii")!=entry["sha256"]:
        raise ValueError(f"Unexpected installed package in {base}")
    exe = base/launcher
    if not exe.is_file() or not (base/binary).is_file():
        raise FileNotFoundError(f"Incomplete world installation at {base}")
    if platform=="Linux" and os.name!="nt" and not os.access(exe,os.X_OK):
        raise PermissionError(f"Linux launcher lost its execute bit: {exe}")
    return exe

def download(mode):
    if mode in ("models","paper","all"):
        for states in weights().values():
            for asset in states.values():
                print(asset["id"], fetch(asset), flush=True)
    if mode == "paper":
        asset = catalog()["A01"]
        with zipfile.ZipFile(fetch(asset)) as z:
            for name in config("flight_provenance.json"):
                print(unpack_flight(z, name, ROOT/"outputs/paper", asset["sha256"]), flush=True)
    if mode in ("world-windows","world-ubuntu","all"):
        platform = {"world-windows":"Win64", "world-ubuntu":"Linux"}.get(mode)
        print(install_world(platform))

