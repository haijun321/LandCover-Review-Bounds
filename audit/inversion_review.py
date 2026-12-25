"""Audit unhulled ratio acceptance, with optional regeneration from prior extracted data."""
import sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
path=here/'records'/'knots.npz'
def prepare(folder):
 sys.path.insert(0,str(Path(folder).resolve()))
 from extra import start,law,load,limits
 out={}
 for j,s in enumerate(['H13J','H18','A7'],1):
  X,y,B,M=load(s);idx=np.where(y>=0)[0]
  for r in range(11):
   if not r:
    G,N,grid,lo,hi,obs,ct,maxm,w=start(s,j,False)
    U=np.random.default_rng(712000+j).random((1000,1024))
   else:
    v,u=np.split(np.random.default_rng(713000+100*j+r).permutation(idx),[len(idx)//5])
    G=B[v,y[v]].sum();N=M[v,y[v]].sum()
    b,m=B[u],M[u];obs=B[u,y[u]];ct=M[u,y[u]]
    a,z=limits(G,N,b,m)[:,0]/100
    grid=np.unique([a,np.clip(0,a,z),z])
    lo=np.stack([(b-t*m).min(1) for t in grid],axis=1)
    hi=np.stack([(b-t*m).max(1) for t in grid],axis=1)
    maxm=m.max(1);w=np.ptp(b,axis=1)
    U=np.random.default_rng(714000+100*j+r).random((200,1024))
   assert len(grid)==3 and grid[1]==0
   h=(lo+hi)/2; f=obs[:,None]-ct[:,None]*grid
   choices={'Uniform':np.ones(len(w))/len(w),'Count':law(maxm),'Zero':law(w),'Endpoints':law((hi-lo).max(1))}
   if r:choices['Triangle']=law(w+max(abs(grid[0]),abs(grid[-1]))*np.ptp(m,axis=1))
   for name,q in choices.items():
    ix=np.searchsorted(np.cumsum(q),U)
    R=((hi-lo)/q[:,None]).max(0);e=R*np.sqrt(np.log(40)/(2*1024))
    H=G-grid*N+h.sum(0)+((f-h)/q[:,None])[ix].mean(1)
    out[f'{s}_{r}_{name}']=np.vstack([grid,e,np.full(3,(G+obs.sum())/(N+ct.sum())),H])
 np.savez_compressed(path,**out)
def check():
 total=split=0;counts={}
 with np.load(path) as data:
  for key in data.files:
   s,num,name=key.split('_');a=data[key];g,e,t=a[:3];H=a[3:]
   total+=len(H)
   target=t[0]
   assert g[0]<=target<=g[-1]
   r=int(target>0);l=(target-g[r])/(g[r+1]-g[r])
   assert np.all(np.abs((1-l)*H[:,r]+l*H[:,r+1])<=(1-l)*e[r]+l*e[r+1]+1e-7)
   # At a rejected middle knot the two affine acceptance segments are disjoint iff both are nonempty.
   cross=np.zeros(len(H),bool)
   for sign in [1,-1]:
    D=sign*H-e
    cross|=(D[:,1]>0)&(D[:,0]<=0)&(D[:,2]<=0)
   n=int(cross.sum())
   if n:
    assert name=='Zero'
    label=(s,'first' if num=='0' else 'further')
    counts[label]=counts.get(label,0)+n
   split+=n
 print('Raw truth coverage',total,'/',total,'  disconnected',split,counts)
 assert (total,split)==(42000,3993) and counts=={('H18','first'):999,('H18','further'):2000,('A7','first'):337,('A7','further'):657}
if __name__=='__main__':
 if len(sys.argv)==3 and sys.argv[1]=='--prepare':prepare(sys.argv[2])
 check()
