"""Run: python fit.py path/to/H18/cache NEW_DIR 6. Inputs x.npy, l.npy, train.npy; test not used."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,sys,hashlib,time,resource,multiprocessing as mp,csv
from scipy.ndimage import uniform_filter as mean,minimum_filter as mn,maximum_filter as mx
from sklearn.ensemble import ExtraTreesClassifier
nr,nc=400,1589
n=nr*nc
def fields():
 rng=np.random.default_rng(20131225)
 for r,c in ((16,16),(14,17)):
  rows=(nr-2)//r;cols=(nc-2)//c;m=rows*cols
  a=np.arange(n)%nr-(nr-rows*r)//2;b=np.arange(n)//nr-(nc-cols*c)//2
  mask=(a>=0)&(b>=0)&(a<rows*r)&(b<cols*c)
  g=np.where(mask,a//r+rows*(b//c),m)
  for j in range(10):
   d=np.zeros(m+1,np.int16);ii=rng.choice(m,int(.5+m*.1),replace=False)
   d[ii]=rng.choice([-nr-1,-1,nr-1,-nr,nr,1-nr,1,nr+1],len(ii))
   yield d[g]
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def features(x):
 a=x.astype('f').reshape(nr,nc,12,4).mean(3);b=a/a.mean(-1,keepdims=True).clip(min=1.)
 feat=np.empty((n,48+12*8+2+25),'f')
 feat[:,:48]=x.reshape(n,48);k=48
 for z in [b]+[r for w in (3,9,21) for u in [mean(a,(w,w,1))] for r in [u,np.sqrt(np.maximum(mean(a*a,(w,w,1))-u*u,0))]]+[mean(b,(9,9,1))]:
  feat[:,k:k+12]=z.reshape(n,12);k+=12
 assert k==144
 feat[:,k]=np.arange(n)//nc;feat[:,k+1]=np.arange(n)%nc
 return feat
def lidar_features(a):
 yield a
 for w in (3,9,21,41):
  u=mean(a,w);lo=mn(a,w);hi=mx(a,w)
  yield from (u,np.sqrt(np.maximum(0,mean(a*a,w)-u*u)),lo,hi,a-u,a-lo)
def init():
 global data
 data=spectral.copy()
def trial(pair):
 s,f=pair;t=time.perf_counter()
 d=D[f];a=L.ravel(order='F')[np.arange(n)+d].reshape(nr,nc,order='F')
 for k,y in enumerate(lidar_features(a),146):data[:,k]=y.ravel()
 assert k==170
 clf=ExtraTreesClassifier(n_estimators=128,n_jobs=1,random_state=s)
 clf.fit(data[T],lab[T]);assert np.array_equal(clf.classes_,np.arange(1,21))
 t1=time.perf_counter()
 p=clf.predict_proba(data).reshape(nr,nc,20)
 p=mean(p,(3,3,1),output=np.float32)
 pred=(p.argmax(2)+1).astype('uint8')
 path=out/f'p{s}_{f:02d}.npz'
 np.savez_compressed(path,pred=pred)
 ans=(s,f,digest(d),digest(pred),round(t1-t,4),round(time.perf_counter()-t,4),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 print(*ans[:2],*ans[-2:],flush=True)
 return ans
if __name__=='__main__':
 start=time.perf_counter()
 base=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
 dig=['02a0d432adc23858e35e54104d0a440372ba375748ec6f1c57aea7a5162e4de8','c545e0ac3e1a84678e3991fd56b1986eaa251e48863afc08710f3a5e6254c5a1','4fed6d54810a3103f3a99087ea3d0becbb9487ccd609322e560d11727d11911d']
 for name,hh in zip(('x','l','train'),dig):assert hashlib.sha256((base/(name+'.npy')).read_bytes()).hexdigest()==hh
 x,L,lab=[np.load(base/(v+'.npy'))for v in ('x','l','train')]
 valid=np.zeros_like(lab,bool);valid[8:392,2:1586]=True;lab=lab.ravel()
 T=np.flatnonzero(valid.ravel()&(lab>0));assert len(T)==1911
 D=[np.zeros(n,'int16'),*fields()];spectral=features(x);del x
 with mp.get_context('fork').Pool(int(sys.argv[3]),initializer=init) as pool:
  with (out/'runs.csv').open('x') as o:
   w=csv.writer(o);w.writerow('seed field offset_sha256 prediction_sha256 features_fit_s total_s peak_worker_KiB'.split())
   for row in pool.imap_unordered(trial,[(s,f)for f in range(21)for s in range(101,111)]):
    w.writerow(row);o.flush()
 print('wall_s',time.perf_counter()-start)
