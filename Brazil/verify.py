"""Separate NumPy verification using the fixed upper-left pixel, no code from extraction."""
import numpy as np, csv,math,time,io,zipfile
from osgeo import gdal,osr
from pathlib import Path
gdal.UseExceptions()
gdal.SetCacheMax(180000000)
tic=time.perf_counter()
g=[gdal.Open(c+'.tif') for c in ['io-lulc','io-lulc-9-class','io-lulc-annual-v02']]
sx=osr.SpatialReference();sx.ImportFromEPSG(4326);sx.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
pr=osr.CoordinateTransformation(sx,g[-1].GetSpatialRef())
offset=[]
for d in g:
 x,y=gdal.ApplyGeoTransform(gdal.InvGeoTransform(d.GetGeoTransform()),200000,8100000)
 offset.append((int(round(x))-1,int(round(y))-1))
 assert max(abs(round(x)-x),abs(round(y)-y))<.5
ref={}
code={'FORMAÇÃO FLORESTAL':2,'FLORESTA PLANTADA':2,'PASTAGEM':11,'FORMAÇÃO CAMPESTRE':11,'LAVOURA TEMPORÁRIA':5,'CANA':5,'RIO, LAGO E OCEANO':1,'INFRAESTRUTURA URBANA':7,'CAMPO ALAGADO E ÁREA PANTANOSA':4,'AFLORAMENTO ROCHOSO':8,'PRAIA E DUNA':8}
z=zipfile.ZipFile('val.zip')
for r in csv.DictReader(io.TextIOWrapper(z.open(z.namelist()[0]),encoding='utf-8')):
 if r['CLASS_2020'] not in code or r['COUNT_2020'] not in ['2','3'] or r['AMOSTRAS']=='Treinamento':continue
 x,y,_=pr.TransformPoint(float(r['LON']),float(r['LAT']))
 i=(8100000-y)//10;j=(x-200000)//10
 if i>=0 and i<20000 and j>=0 and j<60000:ref[int(i),int(j)]=(code[r['CLASS_2020']],int(r['COUNT_2020']),int(r['BORDA_2020']))
print('unique crosswalk locations',len(ref),flush=True)
N=C1=C2=both=0;v=[]
for i in range(0,20000,320):
 n=min(320,20000-i)
 A,B,C=[d.ReadAsArray(x,y+i,60002,n+2)for d,(x,y)in zip(g,offset)]
 A[(A==3)|(A==6)]=11
 ok=np.ones_like(A,dtype=bool)
 for z in (A,B,C):ok &=(z!=0)&(z!=10)
 ok=ok[:-2]&ok[1:-1]&ok[2:]
 ok=ok[:,:-2]&ok[:,1:-1]&ok[:,2:]
 m=ok&(A[1:-1,1:-1]!=B[1:-1,1:-1]);q=ok&(B[1:-1,1:-1]!=C[1:-1,1:-1])
 N+=np.count_nonzero(ok);C1+=np.count_nonzero(m);C2+=np.count_nonzero(q);both+=np.count_nonzero(m&q)
 for (r,c),labels in ref.items():
  if r>=i and r<i+n and ok[r-i,c]:
   v.append((*labels,*[int(z[r-i+1,c+1])for z in (A,B,C)]))
h=np.loadtxt('H.csv',dtype=np.int64,delimiter=',')
assert [N,C1,C2,both]==[h.sum(),h[1:].sum(),h[:,1:].sum(),h[1:,1:].sum()]
assert sorted(v)==sorted(tuple(int(x[k])for k in ('y','votes','edge','A','B','C'))for x in csv.DictReader(open('V.csv')))
print('PASS independent GDAL/OSR and NumPy census, V multiset and all three prediction columns',N,C1,C2,both,len(v),time.perf_counter()-tic)
