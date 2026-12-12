"""Prepare a locked runtime and execute the shared CLI on Windows or Linux."""
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import subprocess
import sys
import time

@contextmanager
def setup_lock(root):
    """Serialize installers targeting the same environment, including double-click launches."""
    directory=root/"outputs"/"environment"
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"dependency-install.lock").open("a+b") as handle:
        if os.name=="nt":
            import msvcrt
            handle.seek(0)
            while True:
                try:
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                    break
                except OSError as error:
                    if error.errno not in (errno.EACCES,errno.EDEADLK):raise
                    time.sleep(.5)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name=="nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)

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
    with setup_lock(root):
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

