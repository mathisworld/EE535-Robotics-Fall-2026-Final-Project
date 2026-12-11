"""Download modes can also be called via either reproduce launcher."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from distribution import download

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["models","paper","world-windows","world-ubuntu","all"])
    download(parser.parse_args().mode)

