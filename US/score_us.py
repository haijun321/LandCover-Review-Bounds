"""python score_us.py RECORDS NEW_DIR. Run with assertions. All input counts are integer. No pixel maps required."""
from pathlib import Path
import sys,hashlib
import numpy as np,pandas as pd
base,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=False)
tt=pd.read_csv(base/'blocks.csv');q=pd.read_csv(base/'support.csv')
q=q.loc[q.index.repeat(q['size'])].reset_index(drop=True)
assert len(q)==559 and (q.c10==q.new).all()
area=int(tt.eligible.sum()); c=int(tt.changed.sum())
assert area==625000000 and len(tt)==25
counts=tt[['s'+str(i) for i in range(9)]].sum().values
assert c==counts.sum()
k=(area+5)//10;B=min(c,k);u=B/c
def prob(h,b):
 above=h[::-1].cumsum()[::-1]-h
 z=np.clip((b-above)/np.maximum(h,1),0,1)
 assert abs(z@h-b)<1e-6
 return z
p=prob(counts,B);d=p-u
# One named revision. For each hidden change the attainable event count is zero or one.
# The minimum/maximum is the best prefix ratio in increasing/decreasing contrast.
def limits(w,g,n):
 assert n>0
 ends=[]
 for sg in [-1,1]:
  ix=np.argsort(-sg*d)
  f=(g+np.r_[0,(d[ix]*w[ix]).cumsum()])/(n+np.r_[0,w[ix].cumsum()])
  v=f[(sg*f).argmax()]
  residual=g-n*v+sg*(w@np.maximum(sg*(d-v),0))
  assert abs(residual)<1.e-6
  ends.extend([100*v,residual])
 lo=g+w@np.minimum(d,0);hi=g+w@np.maximum(d,0)
 bgt=0 if lo>0 else np.inf
 before=lo;after=lo
 if lo<=0 and hi>0:
  z=lo;bgt=0
  for i in np.argsort(-abs(d)):
   if z+abs(d[i])*w[i]>0:
    a=int(np.floor(-z/abs(d[i])))+1
    before=z+(a-1)*abs(d[i]);after=z+a*abs(d[i]);bgt+=a
    assert before<=0<after;break
   z+=abs(d[i])*w[i];bgt+=int(w[i])
 return [*ends,100*lo/B,100*hi/B,bgt,before,after]
def hist(m):return np.bincount(q.score[m],minlength=9)
rows=[];changed=q.old!=q.new
for key,mask in [('all',q.old>0),('initial5000',q.phase1),('selection1',q.selection_type==1),('level1',q.old>0)]:
 a,b,y=q.old,q.new,q.ref
 if key=='level1':a,b,y=a//10,b//10,y//10
 cv=changed&mask;nchg=(a!=b)&mask;hit=nchg&(a==y);correct=nchg&(b==y);N=int(hit.sum())
 check=hist(cv);events=hist(hit);h=counts-check
 if key=='level1':h=tt[['g'+str(i) for i in range(9)]].sum().values-hist(nchg)
 assert (h>=0).all()
 mp=prob(check,u*check.sum())
 G=events@d;gap=100*G/N;D=d[q.score[hit]]
 assert N>1
 leave=100*(G-D)/(N-1)
 obs=[mask.sum(),check.sum(),nchg.sum(),(mask&(a==y)).sum(),(mask&(b==y)).sum(),N,correct.sum(),nchg.sum()-N-correct.sum(),u*N,p@events,G,100*u,100*(p@events)/N,gap,100*((mp-u)@events)/N,u*cv.sum(),p@check,100*N/cv.sum(),100*(p@events)/(p@check),leave.min(),leave.max()]
 rows.append([key,*obs,*limits(h,G,N)])
 if key=='all':
  pd.DataFrame(dict(score=range(9),candidates=counts,inclusion=p,uniform=u,V_changed=check,V_events=events,V_corrected=hist(correct),matched_inclusion=mp)).to_csv(out/'levels.csv',index=False)
columns='subset V C_V V_switch old_correct new_correct N corrected both_wrong uniform_hits priority_hits G uniform_detection priority_detection gain_pp matched_pp uniform_checks_V priority_checks_V yield_uni_pct yield_priority_pct loo_min loo_max lower_pp res_l upper_pp res_h slot_min_pp slot_max_pp kplus previous after'.split()
res=pd.DataFrame(rows,columns=columns);res.to_csv(out/'results.csv',index=False)
print('area changes percentage cap',area,c,100*c/area,k)
print(res.set_index('subset').T.to_string())
print(pd.read_csv(out/'levels.csv').round(4).to_string(index=False))
