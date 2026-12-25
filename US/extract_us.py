"""python extract_us.py INPUT_ROOT NEW_DIR. INPUT_ROOT has tiles/ subfolder. No external truth used to build candidate counts."""
from pathlib import Path
import sys,hashlib,time
import numpy as np,pandas as pd
from reference import read
base,out=map(Path,sys.argv[1:3])
out.mkdir(exist_ok=False);t0=time.monotonic()
labels=np.array([11,12,21,22,23,24,31,41,42,43,52,71,81,82,90,95])
valid=np.isin(np.arange(256),labels)
q,table=read(base)
q['old']=q['new']=q['score']=q['keep']=-1
tiles=[];hist=[];edges={}
grid=np.zeros((250,250,2),np.int64)
for i in range(5):
 for j in range(5):
  image=[]
  for a in ['legacy','annual']:
   with np.load(base/'tiles'/f'{a}_{i}_{j}.npz')as d:z=d['x'];err=float(d['err'])
   assert z.shape==(5002,5002) and err<.15
   if j:assert np.array_equal(edges.pop((a,i,j-1,'east')),z[:,:2])
   if i:assert np.array_equal(edges.pop((a,i-1,j,'south')),z[:2])
   edges[(a,i,j,'east')]=z[:,-2:].copy()
   edges[(a,i,j,'south')]=z[-2:].copy()
   tiles.append([a,i,j,hashlib.sha256(z.tobytes()).hexdigest(),err]);image.append(z)
  h,y=image;x=h[1:-1,1:-1];b=y[1:-1,1:-1]
  keep=valid[x]&valid[b];sc=np.zeros_like(x)
  for r in (0,1,2):
   for c in (0,1,2):
    if (r,c)==(1,1):continue
    nei=h[r:r+5000,c:c+5000]
    sc+=(nei==x);keep&=valid[nei]
  C=keep&(x!=b)
  sel=(q.row//5000==i)&(q.col//5000==j);ix=(q.row[sel]%5000,q.col[sel]%5000)
  for name,arr in zip(['old','new','score','keep'],[x,b,sc,keep]):q.loc[sel,name]=arr[ix].astype(int)
  hist.append([i,j,keep.sum(),C.sum(),*np.bincount(sc[C],minlength=9),*np.bincount(sc[C&(x//10!=b//10)],minlength=9)])
  for k,arr in enumerate([keep,C]):
   grid[i*50:i*50+50,j*50:j*50+50,k]=arr.reshape(50,100,50,100).sum((1,3))
  print('tile',i,j,keep.sum(),C.sum(),round(time.monotonic()-t0,1),flush=True)
assert (q.keep>=0).all()
pd.DataFrame(tiles,columns=['map','row','col','sha256','max_corner_error_m']).to_csv(out/'manifest.csv',index=False)
pd.DataFrame(hist,columns=['row','col','eligible','changed']+['s%d'%k for k in range(9)]+['g%d'%k for k in range(9)]).to_csv(out/'blocks.csv',index=False)
np.savez_compressed(out/'counts_3km.npz',counts=grid)
q=q[q.keep==1].copy();q['phase1']=q.plotid<=5000
assert q.primary_landcover_code.isin(labels).all()
for y in [2019,2020,2021,2022,2023]:
 yy=q.merge(table[table.NLCD_Year==y][['Plot_ID','NLCD_LndCov']],on='Plot_ID',suffixes=['','_test'])
 print('original validation agreement',y,len(yy),(yy.new==yy.NLCD_LndCov_test).sum())
q=q.rename(columns={'primary_landcover_code':'ref','NLCD_LndCov':'c10'})
q[['old','new','score','phase1','ref','c10','selection_type']].groupby(['old','new','score','phase1','ref','c10','selection_type'],as_index=False).size().to_csv(out/'support.csv',index=False)
print('eligible points',len(q),'match official validation',sum(q.new==q.c10),'old/new',sum(q.ref==q.old),sum(q.ref==q.new),'events',sum((q.old!=q.new)&(q.ref==q.old)))
