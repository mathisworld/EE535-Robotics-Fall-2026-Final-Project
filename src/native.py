"""Compile the same double-precision map intersection implementation on both hosts."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from paths import SRC

def library(out):
    source=SRC/"tune_rays.cpp"
    out.mkdir(parents=True,exist_ok=True)
    stem="rays_"+hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    path=(out/(stem+(".dll" if os.name=="nt" else ".so"))).resolve()
    if path.is_file():
        return path
    if os.name!="nt":
        subprocess.run([os.environ.get("CXX","c++"),"-O2","-ffp-contract=off","-shared","-std=c++17","-fPIC",str(source),"-o",str(path)],check=True)
    else:
        args=["cl","/nologo","/EHsc","/LD","/O2","/fp:precise",str(source),"/Fo"+str(path.with_suffix(".obj")),"/link","/OUT:"+str(path),"/IMPLIB:"+str(path.with_suffix(".lib"))]
        if shutil.which("cl"):
            subprocess.run(args,check=True,cwd=out)
        else:
            locator=Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
            install=subprocess.check_output([str(locator),"-latest","-products","*","-requires","Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],text=True).strip()
            vc=Path(install)/"VC/Auxiliary/Build/vcvars64.bat"
            if not vc.is_file():raise RuntimeError("Install Visual Studio Build Tools with Desktop development with C++.")
            script=out/"compile_rays.cmd"
            script.write_text('@echo off\ncall "'+str(vc)+'" >nul || exit /b 1\n'+subprocess.list2cmdline(args)+'\n',encoding="mbcs")
            subprocess.run([os.environ["COMSPEC"],"/d","/c",script.name],check=True,cwd=out)
    return path
