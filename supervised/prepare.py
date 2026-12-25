import numpy as np, scipy.io as io,hashlib,os
from pathlib import Path
base=Path(os.environ.get('H18_RAW','../source18/Houston2018'))
dig=['35a4a9a2bad193740274c6388f18284fc586a2ef5bde579368796fbeec2a58ea','a55fa2d99684078dd0d8039b2ca1349190d86766426a25e8dff7fbd5df036d9b','93f268e576fcf149fab8cb71b4a79691b420e9a3f369f0cbc73e2029639f6286','2d513db197f105b6b82e7039909878862fbe48750a93184017f22ab8f288d0b3']
def load(n):
 p=base/f'houston_{n}.mat'
 assert hashlib.sha256(p.read_bytes()).hexdigest()==dig[['hsi','lidar','gt','index'].index(n)]
 a=io.loadmat(p)
 return a if n=='index' else a[f'houston_{n}']
Path('cache').mkdir(exist_ok=True)
X=load('hsi')[2:1201:3,1:4767:3,:48].copy()
L=load('lidar')[2:1201:3,1:4767:3].copy()
assert X.shape==(400,1589,48) and L.shape==X.shape[:2] and np.isfinite(L).all()
np.save('cache/x',X);np.save('cache/l',L)
gt=load('gt');ix=load('index');total=gt*0
for n in ['train','test']:
 r,c=ix['houston_'+n].T;v=gt*0;v[r,c]=gt[r,c];assert np.count_nonzero(v)==len(r)
 assert not (total*v).any()
 total+=v
 y=v[2:1201:3,1:4767:3];assert np.all(np.bincount(y.ravel())[1:]>0)
 np.save('cache/'+n,y)
 print(n,y.shape,np.bincount(y.ravel()))
assert np.array_equal(total,gt)
