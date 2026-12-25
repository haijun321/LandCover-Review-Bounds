from concurrent.futures import ThreadPoolExecutor
import urllib.request as req,json
from pathlib import Path
from fetch import cc
def probe(c):
 u='https://planetarycomputer.microsoft.com/api/stac/v1/collections/'+c
 col=json.load(req.urlopen(u,timeout=45));item=json.load(req.urlopen(u+'/items/23K-2020',timeout=45));d=item['assets']['data']
 row=dict(url=u,description=col['description'],title=col['title'],license=col['license'],providers=col['providers'],id=item['id'],properties=item['properties'],href=d['href'].split('?')[0],size=d.get('file:size'),values=d['file:values'])
 Path(c+'_meta.json').write_text(json.dumps(row,indent=2))
 print(c,row['title'],row['license'],row['properties'])
with ThreadPoolExecutor(3)as t:list(t.map(probe,cc))
