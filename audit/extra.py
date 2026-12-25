from identify import *
def invert(grid,hh,eps):
 # true value must satisfy |piecewise-linear estimator| <= piecewise-linear radius
 l=np.full(len(hh),np.inf);h=-l.copy()
 for j,(a,b) in enumerate(zip(grid[:-1],grid[1:])):
  lo=np.zeros(len(hh));hi=np.ones(len(hh))
  for side in [-1,1]:
   z=hh[:,j]*side-eps[j];d=hh[:,j+1]*side-eps[j+1]-z
   t=np.divide(-z,d,where=d!=0,out=np.zeros_like(z))
   lo=np.where(d<0,np.maximum(lo,t),lo);hi=np.where(d>0,np.minimum(hi,t),hi)
   lo[(d==0)&(z>0)]=np.inf
  ok=lo<=hi
  l[ok]=np.minimum(l[ok],a+(b-a)*lo[ok]);h[ok]=np.maximum(h[ok],a+(b-a)*hi[ok])
 return l,h
def start(s,j,gen):
 if gen:
  x,y,B,M=load(s);r=np.where(y>=0)[0];r=np.random.default_rng(711000+j).permutation(r)
  v,u=np.split(r,[len(r)//5]);G=B[v,y[v]].sum();N=M[v,y[v]].sum()
  b=B[u];m=M[u]
  a,z=limits(G,N,b,m)[:,0]/100
  grid=np.unique([a,np.clip(0,a,z),z]);assert len(grid)>1
  lo=[];hi=[]
  for t in grid:
   f=b-t*m;lo.append(f.min(1));hi.append(f.max(1))
  obs=B[u,y[u]];ct=M[u,y[u]]
  np.savez_compressed(rec/f'{s}_inversion.npz',G=G,N=N,grid=grid,lo=np.array(lo).T,hi=np.array(hi).T,obs=obs,ct=ct,maxm=m.max(1),w=np.ptp(b,axis=1))
 with np.load(rec/f'{s}_inversion.npz') as d:
  return [d[k] for k in 'G N grid lo hi obs ct maxm w'.split()]
def run(s,j,gen):
 G,N,grid,lo,hi,obs,ct,maxm,w=start(s,j,gen)
 y=(G+obs.sum())/(N+ct.sum());a,z=grid[[0,-1]]
 assert abs((G-a*N)+lo[:,0].sum())<1e-6 and abs((G-z*N)+hi[:,-1].sum())<1e-6
 m=(lo+hi)*.5;v=obs[:,None]-ct[:,None]*grid
 assert ((v>=lo-1e-7)&(v<=hi+1e-7)).all()
 rng=np.random.default_rng(712000+j)
 U=rng.random((1000,1024));d=[]
 for name,q in zip(['Uniform','Count','Width','Band'],[np.ones(len(w))/len(w),law(maxm),law(w),law((hi-lo).max(1))]):
  ix=np.searchsorted(np.cumsum(q),U)
  R=((hi-lo)/q[:,None]).max(0);e=R*np.sqrt(np.log(40)/(2*1024))
  H=G-grid*N+m.sum(0)+((v-m)/q[:,None])[ix].mean(1)
  ll,hh=invert(grid,H,e);valid=ll<=hh
  cover=(ll<=y)&(hh>=y)
  assert np.all(cover | (np.array([abs(np.interp(y,grid,vv)) for vv in H])>=np.interp(y,grid,e)-1e-6))
  d.append([s,name,len(w),G,N,100*y,100*a,100*z,R.max(),(100*(hh-ll)[valid]).mean(),cover.mean(),((ll>0)&valid).mean(),(~valid).sum(),100*ll[0],100*hh[0]])
 return d
def budget(s):
 x,y,B,M=load(s);r=np.where(y>=0)[0]
 G=B[r,y[r]].sum();N=M[r,y[r]].sum();b=B[y<0];m=M[y<0]
 res=[]
 for val in [-10,-5,-2,0,2,5,10]:
  t=val/100;f=b-t*m;a=G-N*t+f.min(1).sum();z=G-N*t+f.max(1).sum();w=np.ptp(f,axis=1);cw=np.cumsum(np.sort(w)[::-1])
  k=lambda d:0 if d<0 else (np.inf if len(cw)==0 or d>=cw[-1] else int(np.searchsorted(cw,d,side='right'))+1)
  res.append([s,val,a,z,k(-a),k(z)])
 return res
if __name__=='__main__':
 rows=[];bud=[];out=Path(sys.argv[1]) if len(sys.argv)>1 else rec;gen='--prepare' in sys.argv
 for j,s in enumerate(['H13J','H18','A7'],1):
  rows+=run(s,j,gen)
  if gen:bud+=budget(s)
 df=pd.DataFrame(rows,columns='site design unknown G N truePP lower upper maxR avgWidth coverage positive empty firstLo firstHi'.split())
 df.to_csv(out/'inversion.csv',index=False);print(df.round(3).to_string(index=False))
 if gen:pd.DataFrame(bud,columns='site targetPP marginLo marginHi minPlus minMinus'.split()).to_csv(out/'budget.csv',index=False)
