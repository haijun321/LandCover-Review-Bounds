"""Small shared helpers for aggregate verification and map reconstruction."""
import os, sys, subprocess, hashlib, csv
from pathlib import Path
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ.pop("PYTHONOPTIMIZE",None)
ROOT=Path(__file__).resolve().parent
BATCHES=("H13","H13R","H18","A7")
SITES=("H13","H18","AUG")
if not __debug__:raise RuntimeError("Enable Python assertions before running this package.")
def digest(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream, "sha256").hexdigest()
def check_files():
    lines=(ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        target,fn=line.split("  ",1)
        assert digest(ROOT/fn)==target,fn
    print("PASS. All",len(lines),"package file digests verified.",flush=True)
def read_keys(base):
    with (base/"fits.csv").open(newline="") as f:
        return {(int(x["seed"]),int(x["field"])):x["labels_sha256"] for x in csv.DictReader(f)}
def check_keys(dense):
    for name in BATCHES:
        ref=read_keys(ROOT/"dense"/name/"results")
        lo=111 if name=="H13R" else 101
        assert len(ref)==210 and set(ref)=={(a,b) for a in range(lo,lo+10) for b in range(21)}
        assert all(len(bytes.fromhex(h))==32 for h in ref.values())
        assert read_keys(dense/name/"results")==ref, "Partition digest index differs from the frozen run in "+name
def python(script,*args,quiet=False):
    p=subprocess.run([sys.executable,"-B",str(script),*map(str,args)],cwd=script.parent,
                     stdout=subprocess.PIPE if quiet else None, text=True, check=True)
    if quiet:return p.stdout
def same_table(x,y,tol=1.e-8):
    import pandas as pd
    a,b=pd.read_csv(x),pd.read_csv(y)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=tol)
def compare_summaries(actual,timing):
    for ref in (ROOT/"frozen"/"summary").glob("*.csv"):
        if not timing and ref.name=="cost.csv":continue
        same_table(ref,actual/ref.name)
