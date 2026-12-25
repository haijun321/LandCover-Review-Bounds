"""Read only the three CSV inputs from MRLC zip bundles. Directory does not contain or distribute supplied imagery."""
import sys,io,zipfile,struct,zlib,urllib.request,hashlib
from pathlib import Path
import numpy as np,pandas as pd
def obtain(path,tag,rng):
 if not path.exists():
  url='https://www.mrlc.gov/downloads/sciweb1/shared/mrlc/data-bundles/Annual_NLCD_CONUSV1_'+tag+'.zip'
  req=urllib.request.Request(url,headers={'Range':'bytes='+rng})
  with urllib.request.urlopen(req,timeout=150)as r:
   assert r.status==206,'use ZIP files downloaded manually if host does not support byte ranges'
   path.write_bytes(r.read())
def read(base):
 obtain(base/'refcoords','Ref_Data_Release','-1400000')
 obtain(base/'ref2.zip','Validation','0-1399999')
 z=zipfile.ZipFile(base/'refcoords')
 def readcsv(b):
  print(hashlib.sha256(b).hexdigest(),len(b),flush=True)
  return pd.read_csv(io.BytesIO(b),low_memory=False)
 x,r=[readcsv(z.read('Annual_NLCD_CONUSV1_Ref_Data_Release/'+k+'.csv'))for k in ['Plot_Coordinates_List_Simple_and_Stratified','NLCD2023_Full8360_AnnualAttributes']]
 with open(base/'ref2.zip','rb')as file:b=file.read(1400000)
 token=b'annual_nlcd_cu_c1v0_vs_lcnext_strs_8360-validation-offset-0-years.csv'
 i=b.rfind(b'PK\x03\x04',0,b.index(token));l,n=struct.unpack('<HH',b[i+26:i+30])
 assert i>=0 and token in b[i+30:i+30+l]
 dec=zlib.decompressobj(-15);raw=dec.decompress(b[i+30+l+n:]);assert dec.eof
 tail=dec.unused_data;assert tail[:4]==b'PK\x07\x08'and int.from_bytes(tail[4:8],'little')==zlib.crc32(raw)
 d=readcsv(raw)
 assert len(x)==8360 and x.plotid.is_unique
 x=x.query('-150000<=x<=599970 and 1425030<=y<=2175000').copy()
 assert x[['x','y']].drop_duplicates().shape[0]==len(x) and (x.x%30==0).all() and (x.y%30==0).all()
 x['row']=(2175000-x.y)//30;x['col']=(x.x+150000)//30
 q=x.merge(r[r.image_year==2021][['plotid','primary_landcover_code','alternate_landcover_code']],on='plotid',how='left',validate='1:1')
 q=q.merge(d.query('NLCD_Year==2021')[['Plot_ID','NLCD_LndCov','Reference_Primary']],left_on='plotid',right_on='Plot_ID',how='left',validate='1:1')
 assert (q.primary_landcover_code==q.Reference_Primary).all()
 return q,d
if __name__=='__main__':
 q,d=read(Path(sys.argv[1]));print(len(q),(q.plotid<=5000).sum(),q.primary_landcover_code.value_counts().to_dict())
