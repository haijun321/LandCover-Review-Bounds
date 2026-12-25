"""python score.py CACHE PRED NEW_OUTPUT. Labels V read here only, after all predictions are fixed."""
from pathlib import Path
import os,sys,time,resource
import numpy as np,pandas as pd,hashlib
from fit import fields,digest
t0=time.perf_counter()
base,path,out=map(Path,sys.argv[1:])
run=pd.read_csv(path/'runs.csv').set_index(['seed','field'])
seeds=range(101,111)
assert len(run)==210 and set(run.index)=={(s,f) for s in seeds for f in range(21)}
out.mkdir(parents=True,exist_ok=False)
offsets=[np.zeros(400*1589,dtype=np.int16),*fields()]
def get(s,f):
 z=np.load(path/f'p{s}_{f:02d}.npz')['pred']
 row=run.loc[(s,f)]
 assert z.shape==(400,1589) and z.min()>=1 and z.max()<=20 and digest(z)==row.prediction_sha256
 assert digest(offsets[f])==row.offset_sha256
 return z
def core(a):return a[8:392,2:1586].ravel()
def check(v,h):
 assert hashlib.sha256((base/(v+'.npy')).read_bytes()).hexdigest()==h
 return core(np.load(base/(v+'.npy'))).astype(int)
tr=check('train','4fed6d54810a3103f3a99087ea3d0becbb9487ccd609322e560d11727d11911d')
test=check('test','21d8b363338d1db72bbe770d375656cafe608675b61d03785393b948a10bb4ce')
V=test>0;U=(tr==0)&~V
assert not np.any(V&(tr!=0)) and (len(V),sum(V),sum(U))==(608256,213759,392586)
ui=np.cumsum(U)-1
olds=[get(s,0)for s in seeds];stack=np.stack([core(a)for a in olds])
dis=10-np.maximum.reduce([(stack==c).sum(0)for c in range(1,21)])
def incl(score,k):
 h=np.bincount(score);p=np.clip((k-(h[::-1].cumsum()[::-1]-h))/np.maximum(h,1),0,1)
 assert abs(p@h-k)<1e-6
 return p[score]
acc=[];rows=[];hist=[]
def metric(s,f,a):
 t=np.bincount(20*(test[V]-1)+a[V]-1,minlength=400).reshape(20,20)
 oa=t.trace()/t.sum();e=t.sum(1)@t.sum(0)/t.sum()**2
 rc=t.diagonal()/t.sum(1)
 acc.append([s,f,oa*100,(oa-e)/(1-e),rc.mean()*100,*list(rc*100)]);hist.append(t)
F=[1,5,10,20];trials=[]
for s,init in zip(seeds,olds):
 a=core(init);metric(s,0,a)
 agree=sum((init[8+i:392+i,2+j:1586+j].ravel()==a).astype('i')for i in (-1,0,1)for j in(-1,0,1) if i or j)
 for f in range(1,21):
  b=core(get(s,f));metric(s,f,b)
  c=np.where(a!=b)[0];nc=len(c);iv=V[c];hit=iv&(a[c]==test[c]);add=U[c]
  trials.append((s,f,ui[c[add]].astype(np.int32),a[c[add]]-1,agree[c].astype(np.uint8),dis[c].astype(np.uint8),add))
  for frac in F:
   cap=int(.5+len(V)*frac/100);k=min(nc,cap);u=k/nc if nc else 0
   p=incl(agree[c],k);q=incl(dis[c],k)
   rows.append([s,f,frac,cap,nc,k,nc>k,iv.sum(),add.sum(),hit.sum(),u*iv.sum(),p[iv].sum(),q[iv].sum(),u*hit.sum(),p[hit].sum(),q[hit].sum()])
acc=pd.DataFrame(acc,columns='seed field OA_pct kappa AA_pct'.split()+['recall_'+str(c) for c in range(1,21)])
acc.to_csv(out/'accuracy.csv',index=False);np.savez_compressed(out/'confusion.npz',hist=np.array(hist))
for frame in [acc[acc.field==0],acc[acc.field>0]]:
 print(frame[['OA_pct','kappa','AA_pct','recall_9','recall_13','recall_10']].agg(['mean','std','min','max']))
df=pd.DataFrame(rows,columns='seed field cap_pct cap candidates slots active C_V C_U N checks_uniform checks_priority checks_disagree hits_uniform hits_priority hits_disagree'.split())
df.to_csv(out/'trials.csv',index=False)
def solve(g,n,b,m):
 ends=[]
 for sg in [-1,1]:
  t=0
  for _ in range(101):
   if b.ndim==2:
    c=(sg*(b-t*m)).argmax(1);ii=(np.arange(len(b)),c)
   else:ii=sg*(b-t*m)>0
   t1=(g+b[ii].sum())/(n+m[ii].sum())
   if abs(t1-t)<1e-13:break
   t=t1
  else:raise ArithmeticError('limit')
  r=sg*(b-t1*m)
  res=g-n*t1+sg*(r.max(1) if b.ndim==2 else np.maximum(r,0)).sum()
  assert abs(res)<1e-6
  ends.append(100*t1)
 return ends
def limits(fr,disagree,g,n):
 M=np.zeros((U.sum(),20),np.int16);B=np.zeros_like(M,dtype=float);starts=[];occ=[]
 for s,f,ix,c,ag,di,add in trials:
  if f==1:bs=np.zeros(len(M));ms=np.zeros(len(M),np.int16)
  k=min(len(ag),int(.5+len(V)*fr/100))
  d=incl(di if disagree else ag,k)[add]-k/max(1,len(ag))
  M[ix,c]+=1;B[ix,c]+=d;bs[ix]+=d;ms[ix]+=1
  val,cnt=np.unique(d,return_counts=True);occ.extend(zip(val*cnt,cnt))
  if f==20:starts.extend(zip(bs[ms>0],ms[ms>0]))
 assert M.sum()==df[df.cap_pct==fr].C_U.sum()
 ar=solve(g,n,*np.array(occ).T);sr=solve(g,n,*np.array(starts).T);lr=solve(g,n,B,M)
 assert ar[0]-1e-8<=sr[0]<=lr[0]+1e-8 and ar[1]+1e-8>=sr[1]>=lr[1]-1e-8
 a=g+B.min(1).sum();z=g+B.max(1).sum()
 w=np.ptp(B,axis=1);k=0 if a>0 else np.inf if z<=0 else np.searchsorted(np.sort(w)[::-1].cumsum(),-a,side='right')+1
 return [*ar,*sr,*lr,k,a,z]
summary=[]
for fr in F:
 d=df[df.cap_pct==fr];n=d.N.sum();assert n>0
 for method in ('priority','disagree'):
  g=d['hits_'+method].sum()-d.hits_uniform.sum()
  if d.active.sum()==0:
   assert g==0 and np.array_equal(d.N,d['hits_'+method]) and np.array_equal(d.N,d.hits_uniform)
   lim=[0]*6+[np.inf,0,0]
  else:lim=limits(fr,method=='disagree',g,n)
  summary.append([fr,method,d.cap.iloc[0],d.active.sum(),d.candidates.min(),d.candidates.median(),d.candidates.max(),d.slots.sum(),n,g,100*g/n,*lim,100*d.hits_uniform.sum()/n,100*d['hits_'+method].sum()/n])
sumdf=pd.DataFrame(summary,columns='cap_pct method cap active min_C med_C max_C slots N G gain_pp occ_lo occ_hi start_lo start_hi sharp_lo sharp_hi kplus margin_low margin_high coverage_uniform coverage_ranked'.split())
sumdf.to_csv(out/'summary.csv',index=False);print(sumdf.to_string(index=False))
print('eval_wall_s',time.perf_counter()-t0,'eval_peak_mib',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
