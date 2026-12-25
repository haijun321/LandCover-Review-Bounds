"""Replay frozen partitions or reconstruct them locally from authorized inputs."""
from tools_local import ROOT,BATCHES,SITES,check_keys,check_files,python,compare_summaries,same_table,digest
import os, shutil, argparse
from pathlib import Path

def original(name,default):
    return Path(os.getenv(name,default)).expanduser().resolve()

def require_inputs():
    for line in (ROOT/"input_files.sha256").read_text().splitlines():
        sig,variable,filename=line.split()
        if variable not in os.environ:raise RuntimeError("Set "+variable+" before fitting.")
        loc=Path(os.environ[variable]).expanduser().resolve()
        os.environ[variable]=str(loc)
        if variable!="HOU_RAW":loc=loc/filename
        if not loc.is_file() or digest(loc)!=sig:raise RuntimeError("Missing or mismatched input "+str(loc))

def main():
    par=argparse.ArgumentParser(description=__doc__)
    par.add_argument("out",type=Path,help="New output directory. Existing directories are refused.")
    opt=par.add_mutually_exclusive_group(required=True)
    opt.add_argument("--archive",type=Path,help="Existing authorized archive root containing dense and newstudy")
    opt.add_argument("--refit",action="store_true",help="Read HOU_RAW, H18_RAW, A7_RAW, prepare and fit all maps")
    par.add_argument("--workers",type=int,default=1)
    args=par.parse_args()
    check_files()
    if args.workers<1:par.error("workers must be positive")
    out=args.out.expanduser().resolve()
    if out.exists():raise FileExistsError(out)
    if (ROOT/"dense")==out or (ROOT/"dense") in out.parents:par.error("Use an output outside the reference dense directory.")
    if args.refit:
        require_inputs()
        out.mkdir(parents=True)
        dense=out/"dense"
        shutil.copytree(ROOT/"dense",dense,ignore=shutil.ignore_patterns("results","fits","cache","__pycache__"))
        os.environ["HOU_FITS"]=str(dense/"H13"/"fits")
        for batch in BATCHES:
            wd=dense/batch
            if batch in ("H18","A7"):python(wd/"prepare.py")
            python(wd/"hsi.py",args.workers)
            python(wd/"run.py",args.workers)
            python(dense/"score.py",batch)
            python(dense/"summary.py",batch)
        for batch in BATCHES:
            for tab in ("design.csv","trials.csv"):
                same_table(ROOT/"dense"/batch/"results"/tab,dense/batch/"results"/tab,tol=1.e-6)
    else:
        archive=args.archive.expanduser().resolve()
        dense=original("DENSE_DIR",archive/"dense")
        os.environ["HOU_RAW"]=str(original("HOU_RAW",archive/"newstudy/houdata/dfc2013.mat"))
        os.environ["HOU_FITS"]=str(original("HOU_FITS",archive/"newstudy/hou/fits"))
        out.mkdir(parents=True)
    os.environ["DENSE_DIR"]=str(dense)
    check_keys(dense)
    for site in SITES:
        python(ROOT/"frozen"/"rebuild.py",out,out/("data_"+site),site)
    python(ROOT/"frozen"/"check.py",out/"summary",out)
    python(ROOT/"frozen"/"crosscheck.py",out)
    compare_summaries(out/"summary",timing=False)
    print("PASS. All map digests, trial checks and non-timing summary values match the reference.")
if __name__=="__main__": main()
