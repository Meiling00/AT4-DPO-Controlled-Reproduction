import argparse, hashlib, json
from pathlib import Path

def main(a,b,output):
    files=("metrics.csv","history.csv","per_pair.csv")
    checks={}
    for f in files:
        aa=(a/f).read_bytes();bb=(b/f).read_bytes()
        checks[f]={"sha256_first":hashlib.sha256(aa).hexdigest(),
                   "sha256_second":hashlib.sha256(bb).hexdigest(),
                   "byte_identical":aa==bb}
    value={"scope":"complete primary experiment replay, same CPU environment, same pinned input",
           "checks":checks,"all_identical":all(x["byte_identical"] for x in checks.values())}
    output.write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps(value,indent=2))
    assert value["all_identical"],"Metrics differ; inspect results before comparing."

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("first",type=Path);p.add_argument("second",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();main(a.first,a.second,a.output)
