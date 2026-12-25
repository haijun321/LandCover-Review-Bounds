from common import *
cache=root/'cache';rec=root/'records'
def load(s):
 g=['H13','H13R'] if s=='H13J' else [s]
 K=site_info(g[0])[2]
 X=np.load(cache/g[0]/'x.npy');y=np.load(cache/g[0]/'y.npy')
 b=np.zeros((len(y),K));m=np.zeros(b.shape,dtype=np.int16);r=np.arange(len(y))
 for t in g:
  assert np.array_equal(y,np.load(cache/t/'y.npy'))
  for f in sorted((cache/t).glob('s*.npz')):
   d=np.load(f);c=d['old'];b[r,c]+=d['b'];m[r,c]+=d['m']
 assert (abs(b)<=m+1e-7).all()
 return X,y,b,m
def law(w,gamma=.1):
 n=len(w);floor=gamma/n
 if w.max()==0:return np.full(n,1./n)
 free=w>0
 while True:
  C=(1-floor*(n-free.sum()))/w[free].sum()
  nf=w*C>floor
  if np.array_equal(nf,free):break
  free=nf
 q=np.maximum(floor,C*w)
 assert abs(q.sum()-1)<1e-12 and q.min()>=floor-1e-15
 return q
def sample(q,n,seed):
 return np.searchsorted(np.cumsum(q),np.random.default_rng(seed).random(n))
