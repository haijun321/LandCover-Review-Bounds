import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import numpy as np, scipy.io as io,scipy.sparse as sp,ctypes as ct,sys,subprocess,time,multiprocessing as mp,hashlib
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
raw=Path(os.environ.get('HOU_RAW','../../newstudy/houdata/dfc2013.mat'))
n=349*1905; K=15
def start(X,seed):
    rng=np.random.default_rng(seed)
    a=np.einsum('ij,ij->i',X,X)
    best=np.full(n,np.inf);ix=[rng.integers(n)]
    for _ in range(35):
        i=ix[-1];v=a+a[i]-2*(X@X[i])
        np.minimum(best,np.maximum(0,v),out=best);best[ix]=0
        c=best.cumsum();ix.append(c.searchsorted(rng.random()*c[-1],side='right'))
    return np.array(ix)
def emb(X,C,checks=None):
    n=len(X); ix=np.empty((n,5),np.int32);wt=np.empty((n,5))
    for a in range(0,n,16000):
        r=slice(a,a+16000);Y=X[r]
        d=np.maximum(0,np.einsum('ij,ij->i',Y,Y)[:,None]+np.einsum('ij,ij->i',C,C)-2*(Y@C.T))
        q=np.argsort(d,axis=1,kind='stable')[:,:6]
        if checks is not None:assert np.array_equal(q[:,0],checks[r])
        v=np.take_along_axis(d,q,axis=1);w=v[:,5:]-v[:,:5];w[w.sum(1)==0]=1
        ix[r]=q[:,:5];wt[r]=w/w.sum(1)[:,None]
    deg=np.bincount(ix.ravel(),weights=wt.ravel(),minlength=36);assert min(deg)>0
    wt/=np.sqrt(deg)[ix];T=sp.csr_matrix((wt.ravel(),ix.ravel(),np.arange(0,5*n+1,5,dtype=np.int32)),shape=(n,36))
    G=(T.T@T).toarray();v,U=np.linalg.eigh((G+G.T)/2);e=v[::-1];F=T@(U[:,::-1][:,:K]/np.sqrt(e[:K]))
    F*=np.sign(F[np.argmax(abs(F),axis=0),np.arange(K)])
    assert np.linalg.norm(F.T@F-np.eye(K))<1e-6
    return np.asfortranarray(F),e
def run(seed):
    t=time.time()
    rows=start(X,seed);C=X[rows].copy();y=np.full(n,-1,dtype=np.int32)
    it=api.solve(ct.c_void_p(X.ctypes.data),ct.c_void_p(C.ctypes.data),n,ct.c_void_p(y.ctypes.data));assert it>0,it
    A=sp.csr_matrix((np.ones(n),(y,np.arange(n))),shape=(36,n))
    assert np.max(abs(A@X/np.bincount(y)[:,None]-C))<1e-8
    H,e=emb(X,C,y);np.save(f'cache/H{seed}',H)
    np.savez(f'cache/ha{seed}',C=C,rows=rows,e=e,it=it)
    print('H ready',seed,it,time.time()-t,flush=True)
if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    assert hashlib.sha256(raw.read_bytes()).hexdigest()=='afca17b81c00655f967b07d4b85d65ac8f0a37c60afcd1e24d508b85a856a178'
    subprocess.run(['g++','-march=native','-fopenmp-simd','-O3','-std=c++17','-shared','-fPIC','hamer.cpp','-o','cache/ham.so'],check=True)
    api=ct.CDLL('./cache/ham.so')
    X=np.array(io.loadmat(raw,variable_names=['data_hs'])['data_hs'].reshape(n,144,order='F'),dtype=float,order='C')
    X-=X.mean(0);X/=np.sqrt(np.einsum('ij,ij->j',X,X)/(n-1));print('loaded',X.shape,flush=True)
    with mp.get_context('fork').Pool(int(sys.argv[1])) as p:p.map(run,[s for s in range(111,121) if not Path(f'cache/ha{s}.npz').exists()],chunksize=1)
