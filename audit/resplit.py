from extra import *
def compare(s,j):
 x,y,B,M=load(s);r0=np.where(y>=0)[0]
 res=[]
 for split in range(1,11):
  r=np.random.default_rng(713000+100*j+split).permutation(r0)
  v,u=np.split(r,[len(r)//5]);G=B[v,y[v]].sum();N=M[v,y[v]].sum();b=B[u];m=M[u]
  a,z=limits(G,N,b,m)[:,0]/100
  grid=np.unique([a,np.clip(0,a,z),z]);assert len(grid)>1
  lo=[];hi=[]
  for t in grid:
   f=b-t*m;lo.append(f.min(1));hi.append(f.max(1))
  obs=B[u,y[u]];ct=M[u,y[u]];target=(G+obs.sum())/(N+ct.sum())
  lo,hi=np.array(lo).T,np.array(hi).T
  h=(lo+hi)*.5;f=obs[:,None]-ct[:,None]*grid;w=np.ptp(b,axis=1)
  rng=np.random.default_rng(714000+100*j+split);U=rng.random((200,1024))
  for name,q in zip(['Uniform','Count','Width','Band','Triangle'],[np.ones(len(w))/len(w),law(m.max(1)),law(w),law((hi-lo).max(1)),law(w+max(abs(a),abs(z))*np.ptp(m,axis=1))]):
   ix=np.searchsorted(np.cumsum(q),U);R=((hi-lo)/q[:,None]).max(0);e=R*np.sqrt(np.log(40)/(2*1024))
   H=G-grid*N+h.sum(0)+((f-h)/q[:,None])[ix].mean(1);ll,hh=invert(grid,H,e);valid=ll<=hh
   res.append([s,split,name,a,z,R.max(),100*(hh-ll)[valid].mean(),((ll<=target)&(hh>=target)).mean(),((ll>0)&valid).mean(),(~valid).sum()])
  print(s,split,flush=True)
 return res
if __name__=='__main__':
 rows=[]
 for j,s in enumerate(['H13J','H18','A7'],1):rows+=compare(s,j)
 d=pd.DataFrame(rows,columns='site split design lo hi maxR width coverage positive empty'.split())
 d.to_csv(rec/'resplit.csv',index=False);print(d.groupby(['site','design'])[['width','coverage','positive','empty']].mean())
