"""Fetch the exact public files used in the reported experiment."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REV="93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
MODEL="https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/"+REV+"/"
DATA="https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/main/helpful-base/"

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def fetch(path,url,expected):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and sha(path)==expected:
        print("OK cached",path);return
    tmp=path.with_suffix(path.suffix+".part")
    with urllib.request.urlopen(url,timeout=180) as src,tmp.open("wb") as dst:
        for b in iter(lambda:src.read(1024*1024),b""):dst.write(b)
    if sha(tmp)!=expected:
        raise RuntimeError("Checksum mismatch: "+str(tmp))
    tmp.replace(path)
    print("OK downloaded",path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path("cache"))
    ap.add_argument("--provenance",type=Path,default=Path("results/provenance.json"))
    ap.add_argument("--manifest",type=Path,default=Path("data/manifest.json"))
    a=ap.parse_args()
    prov=json.loads(a.provenance.read_text());data=json.loads(a.manifest.read_text())
    for f,h in prov["model_file_sha256"].items():
        fetch(a.cache/"model"/f,MODEL+f,h)
    for s,h in data["sha256"].items():
        fetch(a.cache/"data"/f"{s}.jsonl.gz",DATA+f"{s}.jsonl.gz",h)

if __name__=="__main__":main()
