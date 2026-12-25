"""Independent audit from the WCS tiles and official Annual NLCD V1 reference ZIP.
python verify_us.py TILES REFERENCEZIP
Only prints aggregate results. Neighbor halo continuity is tested directly.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import sys,csv,zipfile,io,time
from pathlib import Path
from fractions import Fraction as F
import numpy as np
start=time.time()
folder,reference=map(Path,sys.argv[1:3])
classes=np.array([11,12,21,22,23,24,31,41,42,43,52,71,81,82,90,95])
valid=np.zeros(256,bool);valid[classes]=1
with zipfile.ZipFile(reference) as z:
 def table(s):
  name,=[k for k in z.namelist() if k.endswith(s)]
  with z.open(name) as f:yield from csv.DictReader(io.TextIOWrapper(f,encoding='latin-1'))
 y={int(r['plotid']):int(r['primary_landcover_code']) for r in table('AnnualAttributes.csv') if r['image_year']=='2021'}
 regions={(i,j):[] for i in range(5)for j in range(5)};ids=set()
 for p in table('Stratified.csv'):
  pid=int(p['plotid']);i,er=divmod(2175000-int(p['y']),30);j,ec=divmod(int(p['x'])+150000,30)
  assert er==ec==0 and valid[y[pid]]
  if 0<=i<25000 and 0<=j<25000:
   assert (i,j) not in ids;ids.add((i,j))
   regions[i//5000,j//5000].append((i%5000,j%5000,y[pid],int(p['selection_type'])))
 assert len(y)==8360
print('Reference points',len(ids),flush=True)
edges={};records=[];stats=np.zeros((2,9),dtype='i8');area=0
def load(k,i,j):
 f=folder/f'{k}_{i}_{j}.npz'
 if (k,i,j)==('annual',2,4) and len(sys.argv)>3:f=Path(sys.argv[3])
 while True:
  try:
   with np.load(f) as d:
    assert d['err']<.15;x=d['x']
   break
  except (FileNotFoundError,zipfile.BadZipFile,EOFError):
   if time.time()-start>180:raise
   time.sleep(1)
 assert x.shape==(5002,5002) and x.dtype=='uint8'
 if i:
  diff=np.count_nonzero(edges.pop((k,'row',j))!=x[:2,:]);
  assert not diff, ('MISMATCH seam UD',k,i,j,diff)
 if j:
  diff=np.count_nonzero(edges.pop((k,'col',i))!=x[:,:2]);
  assert not diff, ('MISMATCH seam LR',k,i,j,diff)
 if i!=4:edges[k,'row',j]=x[-2:,:].copy()
 if j!=4:edges[k,'col',i]=x[:,-2:].copy()
 return x
for (i,j),ref in regions.items():
 a=load('legacy',i,j);b=load('annual',i,j)
 X=a[1:-1,1:-1];Y=b[1:-1,1:-1]
 av=valid[a];keep=valid[Y]
 for dy in range(3):
  for dx in range(3):keep &=av[dy:dy+5000,dx:dx+5000]
 area+=int(keep.sum())
 for r,c,v,g in ref:
  if keep[r,c]:
   val=int(X[r,c]);score=int((a[r:r+3,c:c+3]==val).sum())-1
   records.append([val,int(Y[r,c]),v,g,score])
 mask=keep&(X!=Y)
 count=np.zeros_like(X)
 for dy,dx in [(0,0),(0,2),(1,0),(1,2),(2,0),(2,2),(0,1),(2,1)]:
  np.add(count,X==a[dy:dy+5000,dx:dx+5000],out=count)
 stats[0]+=np.bincount(count[mask],minlength=9)
 stats[1]+=np.bincount(count[mask&(X//10!=Y//10)],minlength=9)
 print('tile',i,j,'valid',keep.sum(),'candidate',mask.sum(),'points',len(ref),'elapsed',round(time.time()-start,1),flush=True)
assert not edges
def higher(hist,budget):
 p=[]
 for h in reversed(hist):
  h=int(h)
  take=min(budget,h)
  p.append(F(take)/h if h else F(0))
  budget-=take
 assert budget==0
 return p[::-1]
H=stats[0];C=int(H.sum());K=(area+5)//10
used=min(C,K);u=F(used,C)
p=higher(H,F(used));assert sum(v*int(h)for v,h in zip(p,H))==used
d=[s-u for s in p]
print('Area cap candidate slots fraction u',area,K,C,used,float(u))
print('scores',H.tolist(),'p',[float(v) for v in p])
print('Eligible reference',len(records))
T=np.array(records);assert len(T)==len(ids)
def solve(obs,k):
 x,y,z,phase,score=obs.T
 subset=x!=y
 if k:x,y,z=x//10,y//10,z//10
 changed=x!=y;newerr=changed&(x==z);n=int(newerr.sum());fixed=changed&(y==z)
 print('obs',len(obs),'correct',sum(x==z),sum(y==z),'OA%',100*(x==z).mean(),100*(y==z).mean(),'candidateV',sum(subset),'changedV',sum(changed),'new error',n,'corrected',sum(fixed),'other',sum(changed)-n-sum(fixed))
 assert (x==z).sum()-(y==z).sum()==n-fixed.sum()
 def hist(s):return [int(c) for c in np.bincount(score[s],minlength=9)]
 def dot(a,b):return sum(v*int(c)for v,c in zip(a,b))
 cm=hist(changed);em=hist(newerr);sel=hist(subset)
 print('candidate',sel,'eligible',cm,'error_hist',em)
 if n==0:return
 g=dot(d,em)
 pm=higher(cm,u*sum(cm));gm=dot(pm,em)-n*u
 print('uniform%, priority%, G, gain pp, matched pp',float(100*u),float(100*dot(p,em)/n),float(g),float(100*g/n),float(100*gm/n))
 print('Checks U,P; hits U,P; matched U,P',*[float(z) for z in (u*sum(sel),dot(p,sel),u*n,dot(p,em),u*n,dot(pm,em))])
 print('yield V (U%, P%)',100*n/sum(sel),float(100*dot(p,em)/dot(p,sel)))
 unknown=[int(s)-t for s,t in zip(stats[k],cm)]
 assert min(unknown)>=0
 order=sorted(range(9),key=d.__getitem__)
 # Extremizers select full sorted score classes, or no unknown events.
 def ends(perm):
  nums=g;den=n;v=[nums/den]
  for j in perm:
   nums+=d[j]*unknown[j];den+=unknown[j];v.append(nums/den)
  return v
 lo=min(ends(order));hi=max(ends(order[::-1]))
 assert g-lo*n+sum(min(0,d[j]-lo)*unknown[j] for j in range(9))==0
 assert g-hi*n+sum(max(0,d[j]-hi)*unknown[j] for j in range(9))==0
 ml=g+sum(min(0,d[j])*unknown[j]for j in range(9))
 mh=g+sum(max(0,d[j])*unknown[j]for j in range(9))
 print('bounds pp',float(100*lo),float(100*hi),'margins',float(ml),float(mh),'slot pp',float(100*ml/used),float(100*mh/used))
 def budget(m):
  if m>0:return 0
  ktotal=0
  for j in sorted(range(9),key=lambda j:abs(d[j]),reverse=True):
   w=abs(d[j])
   if m+w*unknown[j]>0:
    h=int((-m)//w)+1
    assert m+w*(h-1)<=0<m+w*h
    print('k',ktotal+h,'before,after',float(m+w*(h-1)),float(m+w*h))
    return ktotal+h
   m+=w*unknown[j];ktotal+=unknown[j]
  return 'inf'
 print('k+,k-',budget(ml),budget(-mh))
for k in (0,1):
 for phase in (0,1):
  print('Level',1 if k else 2,'selection',phase)
  solve(T[T[:,3]==phase] if phase else T,k)
print('PASS',time.time()-start)
