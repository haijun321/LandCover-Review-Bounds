"""The allocation only sees (trial, old cluster, neighbor agreement) counts."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import numpy as np, pandas as pd,scipy.io as io,hashlib,sys
from scipy.optimize import linear_sum_assignment
from hou_diag.analyze import weights
root=Path(__file__).resolve().parent
def lex(m):
 def score(b):
  i,j=linear_sum_assignment(-b);return b[i,j].sum()
 v=score(m);left=list(range(len(m)));p=[]
 for i in range(len(m)):
  for j in left:
   t=[n for n in left if n!=j]
   if m[i,j]+score(m[i+1:,t])==v:
    p.append(j);left=t;v-=m[i,j];break
 assert len(p)==len(m) and v==0
 return np.array(p)
def alloc(h,alpha,strat=False,lam=0):
 if not strat:h=h.sum(axis=-2,keepdims=True)
 # h: trial, group, level. alpha: vector with one sampling fraction per trial.
 l=lam*alpha[:,None,None]
 c=alpha[:,None,None]*h.sum(axis=-1,keepdims=True)
 z=np.cumsum(h[...,::-1],axis=-1)[...,::-1]-h
 left=(1-lam)*c
 p=l+np.clip((left-(1-l)*z)/np.maximum(h,1),0,1-l)
 assert np.allclose((p*h).sum(-1,keepdims=True),c,rtol=0,atol=1e-6)
 assert (p>=l-1e-10).all() and (p<=1+1e-10).all()
 return p
def core(nr,nc):
 r,c=(nr-2)//16*16,(nc-2)//16*16
 u,v=(nr-r)//2,(nc-c)//2
 ix=np.arange(nr*nc).reshape((nr,nc),order='F')[u:u+r,v:v+c].ravel(order='F')
 return ix,v,c
def site_info(site):
 return {'H18':(400,1589,20),'A7':(332,485,7),'H13':(349,1905,15),'H13R':(349,1905,15)}[site]
def total(h):return h.sum((-1,-2))
def count(z,b,i,K):
 return np.bincount(9*z[i]+b[i],minlength=K*9).reshape(K,9)
def scheme(t,r,e,a):
 assert np.all(e<=r) and np.all(r<=t)
 out={'uniform':total(e)*a}
 for lam,suf in [(0.,''),(.5,'_half')]:
  for st,base in [(False,'global'),(True,'strat')]:
   p=alloc(t,a,st,lam);q=alloc(r,a,st,lam)
   # Re-ranking on evaluable changes is a counterfactual diagnostic.
   out[base+'_area'+suf]=total(p*e);out[base+'_matched'+suf]=total(q*e)
   if not lam:
    denom=np.maximum(1,total(r));g=total(p*r)/denom
    gc=(p*r).sum(2)/np.maximum(1,r.sum(2))
    out[base+'_exposure']=(g-a)*total(e)
    out[base+'_between']=((gc-g[:,None])*e.sum(2)).sum(1)
    out[base+'_within']=total((p-gc[:,:,None])*e)
    out[base+'_residual']=out[base+'_between']+out[base+'_within']
    assert np.allclose(out[base+'_residual']+out[base+'_exposure'],out[base+'_area']-out['uniform'])
 return out
