"""With GDAL / pyproj / NumPy. Compile count.cpp as described in README.md."""
from osgeo import gdal
import zipfile,csv,io,sys,math,hashlib,ctypes as ct,json,time
import pyproj,numpy as np
from pathlib import Path
from fetch import cc
url='https://brasil.mapbiomas.org/wp-content/uploads/sites/4/2024/08/mapbiomas_85k_col2_1_points_w_edge_and_edited_v1.csv_-1.zip'
def validation():
 import urllib.request as req
 p=Path('val.zip')
 if not p.exists():p.write_bytes(req.urlopen(url,timeout=90).read())
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='043c8bb9cff486c027e2022a55e32d61e10473df5dfde8df704351252fc63b82'
 cross={'FORMAÇÃO FLORESTAL':2,'FLORESTA PLANTADA':2,'PASTAGEM':11,'FORMAÇÃO CAMPESTRE':11,'LAVOURA TEMPORÁRIA':5,'CANA':5,'RIO, LAGO E OCEANO':1,'INFRAESTRUTURA URBANA':7,'CAMPO ALAGADO E ÁREA PANTANOSA':4,'AFLORAMENTO ROCHOSO':8,'PRAIA E DUNA':8}
 src=zipfile.ZipFile(p)
 f=io.TextIOWrapper(src.open(src.namelist()[0]),encoding='utf-8')
 tx=pyproj.Transformer.from_crs(4326,32723,always_xy=True)
 d={};ex=[0]*5
 for r in csv.DictReader(f):
  ex[0]+=1
  x,y=tx.transform(float(r['LON']),float(r['LAT']))
  i=math.floor((8100000-y)/10);j=math.floor((x-200000)/10)
  if not (0<=i<20000 and 0<=j<60000):continue
  ex[1]+=1
  if r['AMOSTRAS']=='Treinamento':continue
  ex[2]+=1
  n=int(r['COUNT_2020'])
  if n<2:continue
  ex[3]+=1
  cls=r['CLASS_2020']
  if cls not in cross:continue
  ex[4]+=1
  assert (i,j) not in d
  d[i,j]=(cross[cls],n,int(r['BORDA_2020']),cls)
 print('reference counts, total/aoi/nontraining/agreement/used before common mask:',ex,flush=True)
 return d
def main():
 start=time.perf_counter()
 gdal.UseExceptions();gdal.SetCacheMax(200000000)
 d=validation()
 print('gdal',gdal.VersionInfo(),'numpy',np.__version__,'pyproj',pyproj.__version__)
 ras=[]
 for i,name in enumerate(cc):
  meta=json.loads(Path(name+'.json').read_text())
  with open(name+'.tif','rb') as f:
   for a,b,h in meta['parts']:
    f.seek(a);assert hashlib.sha256(f.read(b-a)).hexdigest()==h
  g=gdal.Open(name+'.tif')
  assert g.GetSpatialRef().GetAuthorityCode(None)=='32723'
  x,u,_,y,__,v=g.GetGeoTransform();assert u==10 and v==-10 and x==meta['x'] and y==meta['y']
  row=meta['row0'];col=meta['col0']
  print(name,'offset m',x+col*u-200000,y+row*v-8100000,flush=True)
  assert abs(x+col*u-200000)<=5 and abs(y+row*v-8100000)<=5
  remap=np.zeros(256,np.uint8);remap[[1,2,4,5,7,8,9,11]]=[1,2,4,5,7,8,9,11]
  if i==0:remap[[3,6]]=11
  ras.append((g,row,col,remap))
 lib=ct.CDLL('./count.so');fn=lib.count;fn.argtypes=[ct.c_void_p]*3+[ct.c_int,ct.c_void_p];fn.restype=None
 h=np.zeros((10,10),dtype=np.int64);ref=[]
 for i in range(0,20000,256):
  n=min(256,20000-i)
  t=[]
  for g,r,c,l in ras:
   a=g.ReadAsArray(c-1,r+i-1,60002,n+2)
   assert a.max()<=11
   t.append(l[a])
  fn(*[z.ctypes.data for z in t],n,h.ctypes.data)
  for (p,q),rr in d.items():
   if not i<=p<i+n:continue
   z=np.array([a[p-i:p-i+3,q:q+3]for a in t])
   if not z.min():continue
   a,b,c=map(int,z[:,1,1]);f=0 if a==b else int((z[0]==a).sum());g=0 if b==c else int((z[1]==b).sum())
   ref.append((*rr,a,b,c,f,g))
  if i%2048==0:print('row',i,time.perf_counter()-start,flush=True)
 np.savetxt('H.csv',h,fmt='%d',delimiter=',')
 with open('V.csv','w')as f:
  w=csv.writer(f);w.writerow(['y','votes','edge','original','A','B','C','q1','q2']);w.writerows(ref)
 print('Valid pixels, changes, V',h.sum(),h[1:].sum(),h[:,1:].sum(),len(ref),'wall_s',time.perf_counter()-start)
if __name__=='__main__':main()
