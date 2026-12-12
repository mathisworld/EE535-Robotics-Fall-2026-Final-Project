"""Acquire pinned source revisions and checksum-verified distribution artifacts."""
import hashlib
import html.parser
import http.cookiejar
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import http.client
import urllib.parse
import urllib.request
from paths import ROOT, ASSETS, config

class DownloadMismatch(ValueError):
    """The complete response did not match the published file."""

class Confirmation(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.action=None
        self.params={}
        self.inside=False
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if tag=="form" and attrs.get("id")=="download-form":
            self.inside=True
            self.action=attrs.get("action")
        if tag=="input" and self.inside and attrs.get("name"):
            self.params[attrs["name"]]=attrs.get("value","")
    def handle_endtag(self,tag):
        if tag=="form":self.inside=False

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):h.update(chunk)
    return h.hexdigest()

def _fetch(entry,base):
    path=base/entry["path"]
    def check(p):
        if p.stat().st_size!=entry["bytes"]:raise DownloadMismatch(f"{entry['id']} expected {entry['bytes']} bytes, received {p.stat().st_size} at {p}")
        actual=digest(p)
        if actual!=entry["sha256"]:raise DownloadMismatch(f"{entry['id']} SHA-256 mismatch: {p} ({actual})")
    if path.is_file():
        try:
            check(path)
        except DownloadMismatch:
            rejected=path.with_name(path.name+".invalid-"+str(time.time_ns()))
            path.rename(rejected)
            print(f"Saved damaged download at {rejected}; fetching {entry['id']} again.",flush=True)
        else:
            return path
    url=entry["url"]
    if not url:raise FileNotFoundError(f"{entry.get('id', '')} URL is unset in config/external_assets.json. Place {entry['filename']} at {path}.")
    path.parent.mkdir(parents=True,exist_ok=True)
    share=re.fullmatch(r"https://drive\.google\.com/file/d/([-\w]+)/view(?:\?.*)?",url)
    opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    if share:url="https://drive.usercontent.google.com/download?"+urllib.parse.urlencode(dict(id=share[1],export="download",confirm="t"))
    tmp=None
    try:
        for attempt in range(2):
            with opener.open(url,timeout=45) as response:
                if response.headers.get_content_type()=="text/html":
                    page=Confirmation()
                    page.feed(response.read(1<<20).decode("utf-8","replace"))
                    action=urllib.parse.urljoin(response.url,page.action or "")
                    if not share or attempt or not page.action or urllib.parse.urlsplit(action).hostname not in ("drive.google.com","drive.usercontent.google.com"):
                        raise RuntimeError("Download returned an HTML access or quota page for "+entry["filename"])
                    url=action+"?"+urllib.parse.urlencode(page.params)
                    continue
                print(f"Downloading {entry['id']} {entry['filename']} ({entry['bytes']:,} bytes)",flush=True)
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as output:
                    tmp=Path(output.name)
                    shutil.copyfileobj(response,output,1<<20)
                check(tmp)
                os.replace(tmp,path)
                print(f"Verified {entry['id']} SHA-256 {entry['sha256']}",flush=True)
                return path
        raise RuntimeError("No file returned")
    finally:
        if tmp and tmp.exists():tmp.unlink()

def fetch(entry,base=ROOT):
    for attempt in range(3):
        try:
            return _fetch(entry,base)
        except urllib.error.HTTPError as exc:
            if exc.code not in (408,429,500,502,503,504) or attempt==2:raise
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead,DownloadMismatch):
            if attempt==2:raise
        time.sleep(2**attempt)

REPOS={
    "rpg_e2depth":("https://github.com/uzh-rpg/rpg_e2depth.git","17d453c175d94a6e4e666b4dafb64b072eb2df5d"),
    "monodepth2":("https://github.com/nianticlabs/monodepth2.git","19e16e1c29e103a5a7c6e2f20dc9ac33210aa396"),
    "AirSim":("https://github.com/microsoft/AirSim.git","0b2db65ff1bb78d1a36fd16c71e54de9f0735197")}
def repo(name,dest=None):
    url,rev=REPOS[name]
    dest=dest or ASSETS/name
    if not (dest/".git").is_dir():
        if dest.exists() and any(dest.iterdir()):raise RuntimeError(f"Expected an empty source checkout at {dest}")
        dest.mkdir(parents=True,exist_ok=True)
        subprocess.run(["git","init","--quiet",str(dest)],check=True)
        subprocess.run(["git","-C",str(dest),"remote","add","origin",url],check=True)
    current=subprocess.run(["git","-C",str(dest),"rev-parse","--verify","HEAD"],capture_output=True,text=True)
    if current.returncode:
        fetch_args=["git","-C",str(dest),"fetch","--depth","1"]
        if name=="AirSim":
            subprocess.run(["git","-C",str(dest),"sparse-checkout","set","PythonClient"],check=True)
            fetch_args.append("--filter=blob:none")
        subprocess.run([*fetch_args,"origin",rev],check=True)
        subprocess.run(["git","-C",str(dest),"checkout","--detach",rev],check=True)
    head=subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()
    if head!=rev:raise ValueError(f"{dest} requires revision {rev}, found {head}")
    subprocess.run(["git","-C",str(dest),"diff","--quiet","HEAD","--"],check=True)
    return dest

def prepare_models(selected=True):
    from distribution import weights
    for name,entries in weights().items():
        for kind,entry in entries.items():
            if selected or kind=="official":
                print("Verifying",name,kind,flush=True)
                fetch(entry)
    for name in ("rpg_e2depth","monodepth2"):repo(name)

