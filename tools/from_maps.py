"""Rebuild the primary audit from authorized FMVDC partitions. Local processing only.
Set DENSE_DIR, HOU_FITS, HOU_RAW. Use --sampling to replay the additional audit runs.
Only summary checks are retained. Sensitive intermediates live in a temporary workspace.
"""
import argparse,os,subprocess,sys,tempfile,shutil
from pathlib import Path
import pandas as pd
import numpy as np
if not __debug__: raise RuntimeError('Run without -O')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--sampling',action='store_true')
args=parser.parse_args()
root=Path(__file__).resolve().parents[1]
env=os.environ.copy()
for name in ('DENSE_DIR','HOU_FITS','HOU_RAW'):
    if not env.get(name): raise SystemExit('Set '+name+' first. See REPRODUCE.md.')
    env[name]=str(Path(env[name]).resolve(strict=True))
env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
def same(a,b):
    pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),check_exact=False,check_dtype=False,atol=1e-7,rtol=1e-10)
    print('  verified',a.name,flush=True)
with tempfile.TemporaryDirectory(prefix='landcover-local-') as tmp:
    td=Path(tmp)
    wd=td/'audit';wd.mkdir()
    for f in (root/'audit').glob('*.py'):shutil.copy2(f,wd/f.name)
    def run(*commands):
        print('Rebuilding',Path(commands[0]).name,flush=True)
        proc=subprocess.run([sys.executable,'-B',*commands],env=env,cwd=wd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:
            print(proc.stdout.decode('utf8','replace')[-1500:])
            raise SystemExit('Stage failed: '+str(commands[0]))
    def check(*records):
        for name in records:same(wd/'records'/name,root/'audit'/'records'/name)
    run('extract.py','H13','H13R','H18','A7')
    for name in ['H13','H13R','H18','A7']:check(name+'_check.csv',name+'_events.csv')
    run('identify.py')
    check('bounds.csv')
    run(root/'tools'/'recompute_margins.py',wd/'cache',td/'trace')
    for n in ['roots.csv','thresholds.csv']:same(td/'trace'/n,root/'checks'/n)
    if args.sampling:
        run('design.py','records','--prepare')
        check('design.csv','replicates.csv.gz')
        run('extra.py','records','--prepare')
        check('inversion.csv','budget.csv')
        run('resplit.py')
        check('resplit.csv')
        run('inversion_review.py','--prepare',wd)
        with np.load(wd/'records'/'knots.npz') as a,np.load(root/'audit/records/knots.npz') as b:
            assert set(a.files)==set(b.files)
            for key in a.files:np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=1e-7)
        print('  verified raw knots for 42000 ratio inversions')
print('PASS local partition replay. Sampling replay:',args.sampling)
