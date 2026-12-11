"""Cook the pinned Blocks map and runtime lighting on the target OS."""
import argparse, json, os, shutil, subprocess, sys, zipfile, tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from paths import ROOT,airsim_root
from assets import repo,digest

def engine():
    candidates=[Path(os.environ["UE_ROOT"])] if os.environ.get("UE_ROOT") else []
    if os.name=="nt":candidates += [Path(os.environ["ProgramFiles"])/"Epic Games/UE_4.27"]
    for p in candidates:
        if (p/"Engine/Build/Build.version").exists():
            version=json.loads((p/"Engine/Build/Build.version").read_text())
            if [version[k] for k in ("MajorVersion","MinorVersion","PatchVersion")]==[4,27,2]:return p
    raise RuntimeError("Set UE_ROOT to Unreal Engine 4.27.2 to cook the redistributable world.")
def build():
    windows=os.name=="nt";platform="Win64" if windows else "Linux"
    air=repo("AirSim",airsim_root());source=air/"Unreal/Environments/Blocks"
    plugin=source/"Plugins/AirSim/Source/AirLib"
    if not (plugin/"lib").is_dir():
        subprocess.run([str(air/("build.cmd" if windows else "build.sh"))],cwd=air,check=True)
    ue=engine()
    work=ROOT/"outputs/world_build"/platform
    project=work/"Blocks";project.mkdir(parents=True,exist_ok=True)
    for n in ["Source","Content","Config","Plugins"]:
        shutil.copytree(source/n,project/n,dirs_exist_ok=True,ignore=shutil.ignore_patterns("Binaries","Intermediate","Saved","DerivedDataCache"))
    proj=project/"Blocks.uproject";shutil.copy2(source/proj.name,proj)
    shutil.copy2(ROOT/"world/EE535Lighting.cpp",project/"Source/Blocks/EE535Lighting.cpp")
    rules=project/"Source/Blocks/Blocks.Build.cs"
    rules.write_text(rules.read_text().replace('"InputCore"','"InputCore", "Json"'))
    with (project/"Config/DefaultGame.ini").open("a") as f:
        f.write('\n[/Script/UnrealEd.ProjectPackagingSettings]\n+DirectoriesToAlwaysCook=(Path="/Engine/MapTemplates/Sky")\n')
    tools=ue/"Engine/Build/BatchFiles"
    command=tools/("RunUAT.bat" if windows else "RunUAT.sh")
    archive=work/"archive"
    args=[str(command),"BuildCookRun",f"-project={proj}","-noP4",f"-platform={platform}","-clientconfig=Development","-cook","-build","-stage","-pak","-archive","-compressed","-nodebuginfo","-utf8output","-map=/Game/FlyingCPP/Maps/FlyingExampleMap",f"-archivedirectory={archive}"]
    with (work/"package.log").open("w") as log:
        subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT,cwd=project,env=dict(os.environ,uebp_LogFolder=str(work/"uat_logs"),uebp_FinalLogFolder=str(work/"uat_logs")))
    manifest=ROOT/"config/external_assets.json"
    cfg=json.loads(manifest.read_text())
    entry=cfg["A06" if windows else "A07"]
    dest=ROOT/entry["path"]
    dest.parent.mkdir(exist_ok=True)
    launcher="Blocks.exe" if windows else "Blocks.sh"
    if not list(archive.rglob(launcher)) or not list(archive.rglob("*.pak")):
        raise RuntimeError(f"Cooked launcher or content pak missing in {archive}")
    temp=dest.with_suffix(".partial")
    if windows:
        with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,allowZip64=True) as z:
            for f in archive.rglob("*"):
                if f.is_file() and f.suffix.lower() not in (".pdb",".debug",".sym"):
                    z.write(f,f.relative_to(archive).as_posix())
    else:
        with tarfile.open(temp,"w:gz",dereference=False) as tar:
            for child in archive.iterdir():
                tar.add(child,arcname=child.name,filter=lambda info: None if info.name.endswith((".debug",".sym")) else info)
    temp.replace(dest)
    entry.update(bytes=dest.stat().st_size,sha256=digest(dest),url="")
    manifest.write_text(json.dumps(cfg,indent=2)+"\n")
    print(dest)
if __name__=="__main__":build()
