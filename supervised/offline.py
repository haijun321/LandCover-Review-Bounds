"""Offline arithmetic check from saved trial totals and confusion matrices."""
from pathlib import Path
import pandas as pd, numpy as np
p=Path(__file__).resolve().parent
df=pd.read_csv(p/'observed'/'trials.csv')
si=pd.read_csv(p/'observed'/'summary.csv')
runs=pd.read_csv(p/'runs.csv')
a=pd.read_csv(p/'observed'/'accuracy.csv')
h=np.load(p/'observed'/'confusion.npz')['hist']
assert len(runs)==len(a)==len(h)==210 and len(si)==8 and len(df)==800
assert runs.groupby('field').offset_sha256.nunique().eq(1).all()
assert runs.prediction_sha256.str.len().eq(64).all()
assert (h.sum((1,2))==213759).all()
for m,row in zip(h,a.itertuples()):
 y=m.sum(1);pred=m.sum(0);oa=m.trace()/m.sum();e=y@pred/m.sum()**2
 rc=m.diagonal()/y
 np.testing.assert_allclose([100*oa,(oa-e)/(1-e),100*rc.mean(),*list(100*rc)],row[3:],atol=1e-10)
for r in si.itertuples():
 d=df[df.cap_pct==r.cap_pct];n=d.N.sum();assert len(d)==200
 k=round(r.cap_pct*608256/100)
 assert k==r.cap and (d.slots==np.minimum(d.candidates,k)).all()
 assert (d.candidates>k).sum()==r.active and n==r.N
 g=d['hits_'+r.method].sum()-d.hits_uniform.sum()
 np.testing.assert_allclose([g,100*g/n],[r.G,r.gain_pp],atol=1e-8)
 if r.active==0:
  assert r.G==0 and r.sharp_lo==r.sharp_hi==0 and np.isposinf(r.kplus)
 else:
  assert r.occ_lo-1e-8<=r.start_lo<=r.sharp_lo+1e-8 and r.occ_hi+1e-8>=r.start_hi>=r.sharp_hi-1e-8
print("PASS 210 confusion matrices and 800 trial-budget allocations, 8 coverage comparisons")
