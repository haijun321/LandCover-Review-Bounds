"""Secondary diagnostics. Requires original authorized masks, frozen fits and trial tables.
Use: python -B rebuild.py ARCHIVE_ROOT NEW_OUTDIR H13 H18 AUG
To benchmark per scene, launch a separate process with a different fresh output for each.
"""
from pathlib import Path
import os,sys,hashlib,csv,time,resource
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import scipy.io as io
from scipy.optimize import linear_sum_assignment
import numpy as np
import pandas as pd
root=Path(sys.argv[1]).resolve()
dense=Path(os.getenv('DENSE_DIR',root/'dense'))
out=Path(sys.argv[2]).resolve()
out.mkdir(parents=True,exist_ok=False)
# The matching rules and core follow dense/score.py and audit2/code/extract.py.
def lex(m):
 def opt(q):
  i,j=linear_sum_assignment(-q)
  return int(q[i,j].sum())
 best=opt(m); cols=list(range(len(m)));chosen=[]
 for i in range(len(m)):
  for j in cols:
   rem=[k for k in cols if k!=j]
   if m[i,j]+opt(m[i+1:,rem])==best:
    chosen.append(j);best-=m[i,j];cols=rem;break
 assert len(chosen)==len(m) and best==0
 return np.array(chosen)
def core(h,w):
 a,b=((h-2)//16)*16,((w-2)//16)*16; y,x=(h-a)//2,(w-b)//2
 return np.arange(h*w).reshape((h,w),order='F')[y:y+a,x:x+b].ravel(order='F')
def distribution(level,cap,nb):
 hist=np.bincount(level,minlength=nb)
 above=hist[::-1].cumsum()[::-1]-hist
 p=np.clip((cap-above)/np.maximum(hist,1),0.,1.)
 assert abs(p@hist-cap)<1.e-6
 return p[level],hist
def tables(b,m,G,N):
 # Rows correspond to U, a column to each admissible truth.
 assert N>0 and np.all(np.abs(b)<=m+1e-7)
 n=len(m);ix=np.arange(n)
 answers={}
 for sign,side in [(-1,'low'),(1,'high')]:
  t=0.
  for it in range(1,101):
   c=(sign*(b-t*m)).argmax(1)
   x=b[ix,c].sum();y=m[ix,c].sum()
   f=(G+x)/(N+y)
   if abs(t-f)<1.e-13:break
   t=f
  else:raise ArithmeticError()
  residual=(G-f*N)+sign*(sign*(b-f*m)).max(1).sum()
  assert abs(residual)<1.e-6
  answers.update({side+'_pp':100*f,side+'_B':x,side+'_M':y,side+'_iterations':it,side+'_resid':residual})
 a=G+b.min(1).sum();h=G+b.max(1).sum();w=np.ptp(b,axis=1);cw=np.cumsum(np.sort(w)[::-1])
 k=0 if a>0 else int(np.searchsorted(cw,-a,side='right'))+1
 prev=a+(cw[k-2] if k>=2 else 0) if k else np.nan
 cur=a+(cw[k-1] if k else 0) if k<=len(cw) else np.nan
 answers.update(Flo=a,Fhi=h,kplus=k if k<=len(cw) else np.inf,margin_previous=prev,margin_k=cur)
 return answers
def run(label):
 start0=time.perf_counter()
 site={'H13':'H13','H18':'H18','AUG':'A7'}[label]
 h,w,K={'H13':(349,1905,15),'H18':(400,1589,20),'A7':(332,485,7)}[site]
 if site=='H13':
  mat=Path(os.getenv('HOU_RAW',root/'newstudy/houdata/dfc2013.mat'))
  assert hashlib.sha256(mat.read_bytes()).hexdigest()=='afca17b81c00655f967b07d4b85d65ac8f0a37c60afcd1e24d508b85a856a178'
  ta=io.loadmat(mat,variable_names=['train','test'])
 else:ta={k:np.load(dense/site/'cache'/(k+'.npy')) for k in ['train','test']}
 tr,te=[ta[k].astype(int).ravel(order='F')-1 for k in ['train','test']]
 assert ((tr<0)|(te<0)).all()
 idx=core(h,w);ti=idx[tr[idx]>=0]; vi=idx[te[idx]>=0];ui=idx[(tr[idx]<0)&(te[idx]<0)]
 na=len(idx);n=h*w
 assert (len(ti),len(vi),len(ui))=={'H13':(2832,12080,619456),'H18':(1911,213759,392586),'A7':(711,73757,79132)}[site]
 assert len(vi)+len(ui)+len(ti)==na
 coarse=np.array([0,0,0,1,2,3,4,4,5,5,5,5,5,6,6])
 cap=int(.1*na+.5)
 def tab(a,b):return np.bincount(a*K+b,minlength=K*K).reshape(K,K)
 seeds=list(range(101,121 if site=='H13' else 111))
 batches=[site]+(['H13R'] if site=='H13' else [])
 files={v:(dense/v/'fits' if v!='H13' else Path(os.getenv('HOU_FITS',root/'newstudy/hou/fits'))) for v in batches}
 def rel(k):return pd.concat([pd.read_csv(dense/v/'results'/(k+'.csv')) for v in batches])
 keys=rel('fits').set_index(['seed','field']).labels_sha256.to_dict()
 prior=rel('trials').query("area==10 and split=='release'").set_index(['seed','field'])
 design=rel('design').set_index(['seed','field'])
 def get(s,f):
  src=files[site if s<111 else 'H13R']/f'f{s}_{f:02d}.npz'
  with np.load(src,allow_pickle=False) as f0:v=f0['y']
  assert hashlib.sha256(v.tobytes()).hexdigest()==keys[s,f]
  return v.astype(np.int32)
 # Build old-map model uncertainty without using any V responses.
 conf=np.zeros((len(seeds),21,K,K),dtype=np.int64)
 votes=np.zeros((n,K),np.uint8);ix=np.arange(n);old_fit=[]
 for seed in seeds:
  z=get(seed,0);mapping=lex(tab(z[ti],tr[ti]));old=mapping[z]
  votes[ix,old]+=1;old_fit.append((z,mapping))
 unc=len(seeds)-votes.max(1)
 assert np.all(votes.sum(1)==len(seeds))
 M=np.zeros((len(ui),K),dtype=np.uint16)
 B=np.zeros_like(M,dtype=float);Q=np.zeros_like(B)
 if site=='H13':Ma=np.zeros((len(ui),7),np.uint16);Ba=np.zeros_like(Ma,float)
 Uidx=np.full(n,-1,dtype=np.int32);Uidx[ui]=np.arange(len(ui))
 trials=[]; tt1=time.perf_counter()
 for sn,seed in enumerate(seeds):
  z,oldnm=old_fit[sn];old=oldnm[z]
  conf[sn,0]=tab(te[vi],old[vi])
  agree=np.zeros(n,dtype=np.uint8)
  for a in (-1,1,-h,h,h+1,h-1,1-h,-h-1):agree[idx]+=(z[idx]==z[idx+a])
  for field in range(1,21):
   j=get(seed,field);m=tab(j,z);p=lex(m);v=m[np.arange(K),p].sum();tie=np.zeros(K,bool)
   for g,k in enumerate(p):
    mm=m.copy();mm[g,k]=-n-1
    rows,cols=linear_sum_assignment(-mm);tie[g]=mm[rows,cols].sum()==v
   C=idx[(z[idx]!=p[j[idx]])|tie[j[idx]]]
   nkeep=min(cap,len(C));u=nkeep/len(C) if len(C) else 0.
   pr,h0=distribution(agree[C],nkeep,9)
   pdiff,h1=distribution(unc[C],nkeep,len(seeds)+1)
   ii=prior.loc[(seed,field)];dd=design.loc[(seed,field)]
   assert len(C)==dd.candidates and ii.cap==cap
   assert bool(dd.tie)==bool(tie.any())
   new=lex(m[:,np.argsort(oldnm)]) if tie.any() else oldnm[p]
   conf[sn,field]=tab(te[vi],new[j[vi]])
   inV=te[C]>=0;inU=Uidx[C]>=0
   oc=old[C];nc=new[j[C]];changed=(oc!=nc)
   hit=changed&inV&(oc==te[C])
   assert (inV&changed).sum()==ii.eligible and hit.sum()==ii.events
   assert abs(u*hit.sum()-ii.uniform)<1.e-6 and abs(pr[hit].sum()-ii.global_area)<1.e-6
   add=inU&changed;r=Uidx[C[add]];cc=oc[add]
   M[r,cc]+=1;B[r,cc]+=pr[add]-u;Q[r,cc]+=pdiff[add]-u
   row=[seed,field,len(C),nkeep,int(inV.sum()),int((inV&changed).sum()),int(hit.sum()),u*inV.sum(),pr[inV].sum(),pdiff[inV].sum(),u*hit.sum(),pr[hit].sum(),pdiff[hit].sum()]
   if site=='H13':
    ca,cb=coarse[oc],coarse[nc];cchanged=ca!=cb
    hit_a=cchanged&inV&(ca==coarse[np.maximum(te[C],0)])
    add=inU&cchanged;r=Uidx[C[add]];cc=ca[add]
    Ma[r,cc]+=1;Ba[r,cc]+=pr[add]-u
    row.extend([hit_a.sum(),u*hit_a.sum(),pr[hit_a].sum()])
   trials.append(row)
  print(label,seed,round(time.perf_counter()-start0,3),flush=True)
 tt2=time.perf_counter()
 cols='seed field candidates slots C_V changed_V events_V inspections_V_uniform inspections_V_priority inspections_V_disagree hits_uniform hits_priority hits_disagree'.split()
 if site=='H13':cols+=['events_coarse','hits_coarse_uniform','hits_coarse_priority']
 df=pd.DataFrame(trials,columns=cols)
 df.to_csv(out/(label+'_trials.csv'),index=False)
 np.savez_compressed(out/(label+'_confusion.npz'),confusion=conf,seeds=seeds)
 rows=[];slots=df.slots.sum();N=df.events_V.sum()
 jobs=[('priority',B,M,N,df.hits_priority.sum()-df.hits_uniform.sum()),('disagree',Q,M,N,df.hits_disagree.sum()-df.hits_uniform.sum())]
 if site=='H13':jobs.append(('priority_7groups',Ba,Ma,df.events_coarse.sum(),df.hits_coarse_priority.sum()-df.hits_coarse_uniform.sum()))
 for policy,b,m,den,num in jobs:
  t0=time.perf_counter()
  a=tables(b,m,num,den)
  row=dict(site=label,policy=policy,N=den,G=num,coverage_pp=100*num/den,slots=slots,**a)
  row.update(slot_yield_lo_pp=100*a['Flo']/slots,slot_yield_hi_pp=100*a['Fhi']/slots)
  rows.append(row);print(label,policy,den,num,a,flush=True)
  if policy=='priority':
   oldTime=time.perf_counter()-t0
   # A no-event option is available in addition to all original K classes.
   a=tables(np.pad(b,[(0,0),(0,1)]),np.pad(m,[(0,0),(0,1)]),num,den)
   row=dict(site=label,policy='priority_plus_null',N=den,G=num,coverage_pp=100*num/den,slots=slots,**a)
   row.update(slot_yield_lo_pp=100*a['Flo']/slots,slot_yield_hi_pp=100*a['Fhi']/slots);rows.append(row)
 pd.DataFrame(rows).to_csv(out/(label+'_roots.csv'),index=False)
 tm={'site':label,'old_loading_and_naming_s':tt1-start0,'archived_map_pass_s':tt2-tt1,'priority_root_budget_s':oldTime,'all_s':time.perf_counter()-start0,'max_rss_MiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}
 pd.DataFrame([tm]).to_csv(out/(label+'_cost.csv'),index=False)
 print(tm,flush=True)
for sc in sys.argv[3:]:run(sc)
