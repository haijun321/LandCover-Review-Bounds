import numpy as np, scipy.io as io, hashlib, os
from pathlib import Path
base=Path(os.environ.get('A7_RAW','../augs'))
dig=['6146ccb08f676ee3fd38594184e06cad1f9c177b944442ccf8f86f33a1a9782d','b4c59568e38ce472db43672f3f1aa41eab9d43d8c95faa0dc0623573b59d765b','b912b3807b703cbd511ba0e64fd8e5e040a59abc7ff6d51193dda0868c516d45','87f9c9e0436007768ca7738c300b7c7812541e7043c69addd81c48c3bdc3c9fd']
Path('cache').mkdir(exist_ok=True)
for i,(n,t) in enumerate(zip(['data_HS_LR','data_DSM','TrainImage','TestImage'],['x','l','train','test'])):
 p=base/f'{n}.mat';assert hashlib.sha256(p.read_bytes()).hexdigest()==dig[i]
 v=io.loadmat(p)[n];assert np.isfinite(v).all() and v.shape[:2]==(332,485)
 if i==0:assert v.shape[-1]==180
 if i>=2:
  print(n,np.bincount(v.ravel().astype(int)))
  if i==2:train=v
  else:assert not (v*train).any()
 np.save('cache/'+t,v)
