"""Independent checks of all map accuracies and of newly-wrong event counts."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
acc=pd.read_csv(root/'summary/accuracy.csv')
rec=pd.read_csv(root/'summary/recalls.csv')
n=nref=0
for site in ['H13','H18','AUG']:
 prefix=root/('data_'+site)
 with np.load(prefix/(site+'_confusion.npz')) as s:
  C=s['confusion'];seeds=s['seeds']
 t=pd.read_csv(prefix/(site+'_trials.csv')).set_index(['seed','field'])
 r=pd.read_csv(prefix/(site+'_roots.csv')).set_index('policy')
 a=r.loc['priority'];b=r.loc['priority_plus_null']
 assert a.equals(b)
 K=C.shape[-1]
 y,z=[v.ravel() for v in np.indices((K,K))]
 for phase,c in [('old',C[:,0]),('new',C[:,1:].reshape(-1,K,K))]:
  res=[]
  for mat in c:
   w=mat.ravel()
   res.append([100*accuracy_score(y,z,sample_weight=w),cohen_kappa_score(y,z,sample_weight=w),*list(100*recall_score(y,z,sample_weight=w,average=None))])
   n+=1
  row=acc[(acc.scene==site)&(acc.group==phase)].iloc[0]
  rc=rec[(rec.scene==site)&(rec.group==phase)].sort_values('class_id')
  expected=np.r_[row.OA_pct,row.kappa,rc.recall_pct.values]
  np.testing.assert_allclose(np.mean(res,axis=0),expected,rtol=0,atol=1.e-9)
 # A test change introducing an error, repairing an error, or changing one wrong
 # class to another is in exactly one of three disjoint categories.
 for sid,mat in zip(seeds,C):
  for fid,m in enumerate(mat[1:],start=1):
   x=t.loc[(sid,fid)]
   bad=int(x.events_V)
   repair=bad+int(np.trace(m)-np.trace(mat[0]))
   other=int(x.changed_V)-bad-repair
   assert 0<=bad<=np.trace(mat[0]) and 0<=repair<=np.trace(m) and other>=0
   nref+=1
print('PASS. Weighted scikit-learn scores agree for',n,'maps after aggregation. Change counts are feasible for all',nref,'comparisons. The null option leaves reported priority results unchanged.')
