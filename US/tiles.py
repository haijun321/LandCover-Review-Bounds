"""python tiles.py <cache> [workers, default 3]. Downloads official NLCD WCS windows. Validates and stores lossless tiles."""
import sys,hashlib,time,concurrent.futures as cf,urllib.request as U
import numpy as np
from pathlib import Path
from rasterio.io import MemoryFile
yr=2021
root='https://www.mrlc.gov/geoserver/'
c='Land-Cover-Native_conus_year_data'
def request(a,i,j,part=1,ri=0,cj=0):
 m=5000//part;w=m+2
 x=-150045+150000*j+cj*m*30;y=2175045-150000*i-ri*m*30
 X=x+w*30;Y=y-w*30
 if a=='legacy':
  u=root+'wcs?service=WCS&version=2.0.1&request=GetCoverage&coverageId=mrlc_download__NLCD_2021_Land_Cover_L48'+f'&subset=X({x+1},{X-1})&subset=Y({Y+1},{y-1})&format=image/tiff&compression=LZW'
 else:
  u=root+'mrlc_'+c+'/wcs?service=WCS&version=1.0.0&request=GetCoverage&coverage=mrlc_'+c+':'+c+'&crs=EPSG:5070&bbox='+f'{x},{Y},{X},{y}&width={w}&height={w}&format=geotiff&TIME={yr}-01-01T00:00:00.000Z'
 return u,x,y,w
def one(a,i,j,part=1,ri=0,cj=0):
 u,x,y,w=request(a,i,j,part,ri,cj)
 with U.urlopen(u,timeout=130) as f:b=f.read()
 if b[:2] not in (b'MM',b'II'):raise RuntimeError(str(b[:900]))
 with MemoryFile(b) as mf,mf.open()as src:
  assert src.crs.to_epsg()==5070 and src.width==src.height==w and src.count==1,(src.crs,src.shape)
  err=max(abs(s-t)for s,t in zip(src.bounds,(x,y-30*w,x+30*w,y)))
  assert err<.15,(src.bounds,err)
  v=src.read(1)
  assert v.dtype==np.uint8
 return v,err
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def task(args):
 base,a,i,j=args
 out=base/f'{a}_{i}_{j}.npz'
 if out.exists():return
 for t in range(3):
  try:
   if t<=1 and (a,i,j)!=("annual",2,4):v,e=one(a,i,j)
   else:
    v=np.zeros((5002,5002),'uint8');e=0
    for r in range(2):
     for s in range(2):
      p,ee=one(a,i,j,2,r,s)
      v[r*2500:r*2500+2502,s*2500:s*2500+2502]=p;e=max(e,ee)
   if np.any((v==250)|(v==0)):raise ValueError("Incomplete tile")
   np.savez_compressed(out,x=v,err=e)
   print(a,i,j,digest(v),e,flush=True);return
  except Exception as exc:
   print('retry',a,i,j,str(exc)[:180],flush=True);time.sleep(4+6*t)
 raise RuntimeError(out)
if __name__=='__main__':
 base=Path(sys.argv[1]);base.mkdir(exist_ok=True)
 with cf.ThreadPoolExecutor(max_workers=int(sys.argv[2])if len(sys.argv)>2 else 3) as pool:
  list(pool.map(task,[(base,a,i,j)for i in range(5)for j in range(5)for a in ('annual','legacy')]))
