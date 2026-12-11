"""Prepare a locked runtime and execute the shared CLI on Windows or Linux."""
import os
from pathlib import Path
import subprocess
import sys

def main():
    root=Path(__file__).resolve().parents[1]
    os.chdir(root)
    env=dict(os.environ)
    # Ignore unrelated Python packages that happen to be available in the parent shell.
    env.pop("PYTHONPATH",None);env.pop("VIRTUAL_ENV",None)
    env.update(PYTHONUTF8="1",PYTHONNOUSERSITE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",MPLBACKEND="Agg")
    venv=root/".venv"
    python=venv/("Scripts/python.exe" if os.name=="nt" else "bin/python")
    def run(args):subprocess.run(args,env=env,cwd=root,check=True)
    wheelhouse=env.get("EE535_WHEELHOUSE")
    if wheelhouse:
        print("Preparing from an offline wheelhouse using the project lock.",flush=True)
        requirements=root/"outputs/environment/requirements.txt"
        requirements.parent.mkdir(parents=True,exist_ok=True)
        if not python.is_file():run(["uv","venv","--python","3.10.20",str(venv)])
        with open(os.devnull,"w") as quiet:
            subprocess.run(["uv","export","--frozen","--format","requirements.txt","--no-hashes","--no-emit-project","--output-file",str(requirements)],env=env,stdout=quiet,check=True)
        run(["uv","pip","install","--python",str(python),"--no-index","--find-links",wheelhouse,"-r",str(requirements)])
        run(["uv","pip","check","--python",str(python)])
    else:
        run(["uv","sync","--frozen","--python","3.10.20"])
    return subprocess.call([str(python),"-u",str(root/"src/main.py"),*sys.argv[1:]],env=env)
if __name__=="__main__":sys.exit(main())

