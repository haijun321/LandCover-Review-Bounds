"""Offline check of the bundled aggregate histograms. No input images or fitting."""
from tools_local import ROOT,BATCHES,SITES,check_keys,check_files,python,same_table,compare_summaries
import shutil,tempfile
from pathlib import Path
def main():
    check_files()
    check_keys(ROOT/"dense")
    for source in ROOT.rglob("*.py"):
        if "fresh" not in source.parts:compile(source.read_bytes(),str(source),"exec")
    with tempfile.TemporaryDirectory(prefix=".verify-",dir=ROOT) as td:
        path=Path(td)
        work=path/"dense"
        shutil.copytree(ROOT/"dense",work)
        for batch in BATCHES:
            for s in ("trials.csv","estimates.csv","by_seed.csv"):
                (work/batch/"results"/s).unlink()
        python(work/"summary.py",*BATCHES,quiet=True)
        for batch in BATCHES:
            for s in ("trials.csv","estimates.csv","by_seed.csv"):
                same_table(ROOT/"dense"/batch/"results"/s,work/batch/"results"/s)
        print("PASS. Four batches of allocation, resampling and per-seed tables rebuilt from histograms.",flush=True)
        report=python(ROOT/"frozen"/"check.py",path/"summary",quiet=True)
        print(report.splitlines()[-1],flush=True)
        compare_summaries(path/"summary",timing=True)
        python(ROOT/"frozen"/"crosscheck.py")
        import pandas as pd
        for site in SITES:
            bs=("H13","H13R") if site=="H13" else (("H18",) if site=="H18" else ("A7",))
            ref=pd.concat([pd.read_csv(work/b/"results"/"trials.csv") for b in bs])
            ref=ref.loc[(ref.area==10)&(ref.split=="release"),["seed","field","d","eligible","events","uniform","global_area"]]
            extra=pd.read_csv(ROOT/"frozen"/("data_"+site)/(site+"_trials.csv"))
            extra=extra[["seed","field","candidates","changed_V","events_V","hits_uniform","hits_priority"]].copy()
            extra.columns=ref.columns
            pd.testing.assert_frame_equal(ref.reset_index(drop=True),extra,check_dtype=False,check_exact=False,atol=1.e-6,rtol=0)
        print("PASS. Trial keys, candidate counts, changes, events and hits agree across both analyses.")
if __name__=="__main__":main()
