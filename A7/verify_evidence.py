"""Secondary checks of archived, aggregate review statistics. No image data or refitting.
Run with Python 3.12 and NumPy 2.x. Results are written only in a fresh temporary directory
unless an unused output directory is specified as the first argument.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np, csv,sys,tempfile
folder=Path(__file__).resolve().parent/'data'
dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(tempfile.mkdtemp())/'results'
dest.mkdir(parents=True,exist_ok=False)
def write(name,heads,rows):
 with (dest/name).open('w',encoding='utf-8',newline='') as f:
  w=csv.writer(f);w.writerow(heads.split());w.writerows(rows)
def inv(g,h,e):
 # Each half interval satisfies two simultaneous linear inequalities in a segment coordinate.
 low=[];high=[]
 for j in range(2):
  left=np.zeros(len(h));right=np.ones(len(h))
  for sign in (-1,1):
   val=sign*h-e
   slope=val[:,j+1]-val[:,j]
   root=np.divide(-val[:,j],slope,where=slope!=0,out=np.zeros_like(slope))
   left=np.where(slope<0,np.maximum(left,root),left);right=np.where(slope>0,np.minimum(right,root),right)
   left[(slope==0)&(val[:,j]>0)]=np.inf
  good=left<=right
  low.append(np.where(good,g[j]+(g[j+1]-g[j])*left,np.inf))
  high.append(np.where(good,g[j]+(g[j+1]-g[j])*right,-np.inf))
 lo=np.minimum(*low);hi=np.maximum(*high)
 assert np.all(lo<=hi)
 return lo,hi,high[0]<low[1],np.isfinite(high[0])&np.isfinite(low[1])
agg=defaultdict(lambda:np.zeros(7));bygroup=[]
with np.load(folder.parents[1]/'audit'/'records'/'knots.npz',allow_pickle=False) as store:
 for key in store.files:
  s,sp,law=key.split('_');tag='initial' if sp=='0' else 'additional'
  a=store[key];g,e,true=a[:3];h=a[3:];target=true[0]
  assert len(g)==3 and g[0]<g[1]==0<g[2] and np.all(e>=0)
  assert len(h)==(1000 if sp=='0' else 200)
  lo,hi,gap,present=inv(g,h,e)
  split=gap&present
  direct=h[:,1]-e[1]>0;outer=lo>0
  # Check the true value in the original set without filling the gaps.
  j=int(target>0);w=(target-g[j])/(g[j+1]-g[j])
  cover=np.abs((1-w)*h[:,j]+w*h[:,j+1])<=(1-w)*e[j]+w*e[j+1]+1e-8
  assert cover.all() and ((lo<=target)&(target<=hi)).all()
  d=np.array([len(h),direct.sum(),outer.sum(),split.sum(),(direct!=outer).sum(),cover.sum(),(hi-lo).sum()*100])
  agg[s,tag,law]+=d
  bygroup.append([s,sp,law,*map(int,d[:6]),d[6]/d[0]])
write('sign_each_split.csv','scene split design n direct_positive hull_positive separated disagree true_covered mean_width_pp',bygroup)
ans=[]
for (s,tag,l),v in agg.items():
 ans.append([s,tag,l,*map(int,v[:6]),v[6]/v[0]])
 if l=='Zero':print('SIGN',ans[-1])
write('sign_summary.csv','scene group design n direct_positive hull_positive separated disagree true_covered mean_width_pp',ans)
tot=np.sum(np.array(list(agg.values())),axis=0)
print('Total actual checks',tot[:6])
assert tot[0]==tot[5]==42000 and tot[3]==3993
for s,ref in [('H13J',(3000,3000)),('H18',(2999,0)),('A7',(994,0))]:
 t=agg[s,'initial','Zero']+agg[s,'additional','Zero']
 assert t[0]==3000 and tuple(t[1:3])==ref and t[3]==t[4]==t[1]-t[2]
rows=[];detail=[]
for s in ('H18','A7'):
 with np.load(folder/f'mask_{s}.npz',allow_pickle=False) as z:
  t=z['trial_counts'];size=int(z['target']);assert t.shape==(200,200,6)
 r=t.sum(axis=0)
 # Per mask: total event count and uniform/global area expected hits across 200 trials.
 for k,name in [(2,'area'),(4,'matched')]:
  score=100*(r[:,k]-r[:,1])/r[:,0]
  for b,typ in enumerate(['pixel','block']):
   v=score[b*100:(b+1)*100]
   rows.append([s,typ,name,size,len(v),int((v>0).sum()),*np.percentile(v,[2.5,50,97.5])])
   if name=='area':print('MASK',rows[-1])
   detail.extend([[s,typ,name,size,i+1,sc] for i,sc in enumerate(v)])
write('mask_summary.csv','scene mask contrast pixels reps positive q025 median q975',rows)
write('mask_each.csv','scene mask contrast pixels replicate gain_pp',detail)
def ranked(table,slots):
 before=table[:,::-1].cumsum(1)[:,::-1]-table
 return np.clip((slots[:,None]-before)/np.maximum(table,1),0,1)
records=defaultdict(list)
with open(folder/'levels.csv') as f:
 for r in csv.DictReader(f):
  if r['protocol']=='release':records[{'H13R':'H13J','H13':'H13J'}.get(r['group'],r['group'])].append(r)
out=[]
for s,t in records.items():
 assert len(t)==(400 if s=='H13J' else 200)
 C,A,E=[np.array([[int(r[key+'_'+str(m)]) for m in range(9)]for r in t])for key in 'CAE']
 x=C.sum(1);assert np.all(E<=A) and np.all(A<=C)
 core=int(t[0]['core']);assert all(int(r['core'])==core for r in t)
 for pct in (1,5,10,20):
  cap=int(pct*core/100+.5);u=np.minimum(1.,cap/np.maximum(x,1))
  p=ranked(C,np.minimum(x,cap));mp=ranked(A,u*A.sum(1))
  assert np.allclose((p*C).sum(1),np.minimum(x,cap))
  assert np.allclose((mp*A).sum(1),u*A.sum(1))
  area=100*((p-u[:,None])*E).sum()/E.sum()
  matched=100*((mp-u[:,None])*E).sum()/E.sum()
  share=100*E[x>cap].sum()/E.sum()
  out.append([s,pct,cap,len(t),int((x>cap).sum()),share,area,matched])
  print('BUDGET',s,pct,round(area,3),round(matched,3),int((x>cap).sum()),round(share,2))
write('budget.csv','scene percent cap trials constrained event_share_pct area_gain_pp matched_gain_pp',out)

# Optional: a conservative ratio projection for each Zero sample.
# This check uses only the h(0) limits of a *single* fixed-threshold procedure.
with np.load(folder.parents[1]/'audit'/'records'/'knots.npz',allow_pickle=False) as store:
 out=[]
 with open(folder/'denominator.csv') as f:
  for record in csv.DictReader(f):
   s=record['scene'];split=int(record['split']);dmin=int(record['N_known']);dmax=dmin+int(record['sum_unknown_upper'])
   mat=store[f'{s}_{split}_Zero'];grid,eps,truth=mat[:3];HH=mat[3:]
   assert dmin>0 and grid[1]==0
   limits=HH[:,1,None]+np.array([-1,1])[None,:]*eps[1]
   corners=limits[:,:,None]/np.array([dmin,dmax])[None,None,:]
   a=np.maximum(grid[0],corners.min((1,2)));b=np.minimum(grid[-1],corners.max((1,2)))
   assert (a<=b).all() and ((a>0)==(limits[:,0]>0)).all()
   out.append([s,split,dmin,dmax,len(HH),int(((a<=truth[0])&(truth[0]<=b)).sum()),int((a>0).sum()),100*(b-a).mean(),limits[0,0],100*a[0],100*b[0]])
   if s=='H18' and split==0:
    lower=HH[0]-eps;upper=HH[0]+eps
    assert np.all(upper>=0) and lower[0]<0<lower[1] and lower[2]<0
    t=grid[:-1]-lower[:-1]*np.diff(grid)/np.diff(lower)
    write('H18_first.csv','lo_pp left_end_pp right_start_pp hi_pp h0 radius0 lower_hit',[[100*grid[0],100*t[0],100*t[1],100*grid[2],HH[0,1],eps[1],lower[1]]])
    print('H18 initial sample 1',100*grid[0],100*t,100*grid[2],lower[1])
 write('optional_projection.csv','scene split Dmin Dmax n covered positive mean_width_pp first_lower_hits first_lower_pp first_upper_pp',out)

print('Output at',dest)
