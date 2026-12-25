"""python fetch.py. Public STAC signed URLs requested anonymously, no keys saved."""
import urllib.request as req, json,struct,os,sys,hashlib,math,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cc=['io-lulc','io-lulc-9-class','io-lulc-annual-v02']
def get(url,a,b):
 for i in range(3):
  try:
   with req.urlopen(req.Request(url,headers={'Range':f'bytes={a}-{b-1}'}),timeout=100) as s:
    assert s.status==206 and s.headers['Content-Range'].startswith(f'bytes {a}-{b-1}/'),s.headers.get('Content-Range')
    data=s.read();assert len(data)==b-a
    return data
  except Exception as e:
   if i==2:raise
   time.sleep(2)
def save(c):
 u='https://planetarycomputer.microsoft.com/api/stac/v1/collections/'+c+'/items/23K-2020?sign=true'
 r=json.load(req.urlopen(u,timeout=40));d=r['assets']['data'];url=d['href']
 path=Path(c+'.tif')
 a=0;b=2097152
 data=get(url,a,b); big=data[2]==43
 if big:
  i=struct.unpack_from('<Q',data,8)[0];cnt=struct.unpack_from('<Q',data,i)[0];di=8;dn=20;ff='<HHQQ'
 else:
  i=struct.unpack_from('<I',data,4)[0];cnt=struct.unpack_from('<H',data,i)[0];di=2;dn=12;ff='<HHII'
 tags={t[0]:t[1:]for t in [struct.unpack_from(ff,data,i+di+dn*j)for j in range(cnt)]}
 x,y=struct.unpack_from('<dd',data,tags[33922][2]+24)
 w,h=[tags[k][2]for k in [256,257]]
 assert tags[322][2]==tags[323][2]==256 and struct.unpack_from('<dd',data,tags[33550][2])==(10.,10.)
 row0=math.floor((y-8099995)/10);col0=math.floor((200005-x)/10)
 blocks=(w+255)//256
 lo=(row0-1)//256*blocks+(col0-1)//256;hi=(row0+20000)//256*blocks+(col0+60000)//256
 def tab(tag):
  t,k,p=tags[tag];return struct.unpack_from('<'+str(k)+{4:'I',16:'Q'}[t],data,p)
 off,siz=tab(324),tab(325)
 loByte=min(off[j]for j in range(lo,hi+1)if siz[j]);hiByte=max(off[j]+siz[j]for j in range(lo,hi+1)if siz[j])
 print(c,w,h,x,y,col0,row0,loByte,hiByte,hiByte-loByte,flush=True)
 obj=dict(collection=c,item=r['id'],url=url.split('?')[0],size=d.get('file:size'),crs='EPSG:32723',x=x,y=y,w=w,h=h,row0=row0,col0=col0,lo=loByte,hi=hiByte)
 if hiByte-loByte>120000000:raise ValueError('check transfer')
 step=1024*1024*10
 parts=[(a,b)]+[(p,min(hiByte,p+step)) for p in range(loByte,hiByte,step)]
 def chunk(pair):
  a,b=pair;f=Path(c+'_'+str(a)+'.bin')
  if not f.exists():
   v=get(url,a,b) if a else data
   assert len(v)==b-a
   f.write_bytes(v)
  print(c,a,'ok',flush=True)
 with ThreadPoolExecutor(3)as t:list(t.map(chunk,parts))
 obj['parts']=[]
 with open(path,'wb') as ff:
  for a,b in parts:
   f=Path(c+'_'+str(a)+'.bin');v=f.read_bytes();assert len(v)==b-a
   ff.seek(a);ff.write(v);obj['parts'].append([a,b,hashlib.sha256(v).hexdigest()])
 Path(c+'.json').write_text(json.dumps(obj,indent=2))
 for a,b in parts:Path(c+'_'+str(a)+'.bin').unlink()
if __name__=='__main__':
 with ThreadPoolExecutor(3)as t:list(t.map(save,cc))
