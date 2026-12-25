"""Figure 5 from frozen summary counts. Requires NumPy, Inkscape and Lato."""
from pathlib import Path
import numpy as np
import base64, zlib, struct, csv, subprocess, html
d=Path(__file__).resolve().parent
x=np.load(d/'counts_3km.npz')['counts']
pairs=list(csv.DictReader((d/'areas.csv').open(encoding='utf8')))
assert x.shape==(250,250,2) and x.sum((0,1)).tolist()==[625000000,92184917]
assert (x[:,:,0]==10000).all()
v=100*x[:,:,1]/x[:,:,0]
w=136*72/25.4;h=177
navy,teal,rust,muted,rule,grid='#122E46','#00776F','#B14911','#435F73','#AFC4CE','#DCE6EC'
colors=['#F1F5F3','#B6DED4','#63B6AD','#188985','#105267','#162F51']
def png(c):
 def chunk(typ,x):
  return struct.pack('!I',len(x))+typ+x+struct.pack('!I',zlib.crc32(typ+x))
 return (b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!IIBBBBB',c.shape[1],c.shape[0],8,2,0,0,0))
         +chunk(b'IDAT',zlib.compress(b''.join(b'\0'+row.tobytes() for row in c),9))+chunk(b'IEND',b''))
ramp=np.array([list(bytes.fromhex(s[1:]))for s in colors])
rgb=np.stack([np.interp(v,np.linspace(0,40,len(colors)),a)for a in ramp.T],2)
img=base64.b64encode(png(np.rint(rgb).astype('uint8'))).decode()
s=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="136mm" height="{h*25.4/72}mm" viewBox="0 0 {w} {h}">','<title>Revision extent and fixed review capacity</title>',
'<desc>Left, local share of NLCD class changes within a central US square. Right, the shares for the US and two Brazil comparisons against the same ten percent area cap.</desc>',
'<defs><linearGradient id="ramp">'+''.join(f'<stop offset="{i/(len(colors)-1)}" stop-color="{a}"/>'for i,a in enumerate(colors))+'</linearGradient></defs>']
a=s.append
def text(x,y,content,sz=8.65,c=navy,b=0,anc='start'):
 a(f'<text x="{x}" y="{y}" font-family="Lato" font-size="{sz}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{anc}">{html.escape(content)}</text>')
def rect(x,y,dx,dy,c,b='none',sw=.4):
 a(f'<rect x="{x}" y="{y}" width="{dx}" height="{dy}" fill="{c}" stroke="{b}" stroke-width="{sw}"/>')
def path(d,c,w=.6,dash='none',fill='none'):
 a(f'<path d="{d}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}" fill="{fill}"/>')
rect(0,0,w,h,'white')
a('<g id="US_NLCD_2021">')
text(2,10,'(a)  Central US, NLCD 2021',9.85,navy,1)
m=134
a(f'<image x="2" y="17" width="{m}" height="{m}" style="image-rendering:optimizeSpeed" xlink:href="data:image/png;base64,{img}"/>')
rect(2,17,m,m,'none',rule,.36)
# EPSG:5070 central meridian at easting 0, exactly 1/5 across the window.
xl=2+m*(150015/750000)
rect(xl-6.1,17.8,12.2,21.9,'white')
text(xl,26.4,'N',8.35,navy,1,'middle')
path(f'M{xl} 28 L{xl+3.5} 38 L{xl} 35.6 L{xl-3.5} 38 Z',navy,.6,fill='white')
path(f'M{xl} 28 V35.6 L{xl-3.5} 38 Z',navy,.2,fill=navy)
# Nominal projected scale. 150 km = 50 of the original 250 tiles.
sl=m*150/750
rect(102,133.4,33.7,17.1,'white')
text(118.8,142,'150 km',8.3,navy,1,'middle')
rect(118.8-sl/2,144.5,sl,3,'white',navy,.65);rect(118.8-sl/2,144.5,sl/2,3,navy)
rect(5,155.6,120,6.5,'url(#ramp)',rule,.3)
for i,label in enumerate(['0%','10%','20%','30%','≥40%']):
 q=5+30*i
 path(f'M{q} 162.1 v2.4',navy,.5)
 text(q if i else 7,174,label,8.35,navy,False,'middle')
a('</g>')
path('M146 0 V176',rule,.62)
a('<g id="area_comparison">')
text(156,10,'(b)  Candidate area and review capacity',9.85,navy,1)
text(156,24,'Changed pixels as a share of eligible pixels',8.9,muted)
base=218;factor=8.85
for i in (0,5,10,15):
 q=base+i*factor
 path(f'M{q} 46 V139',grid if i!=0 else rule,.6)
 text(q,151,str(i)+'%',8.5,muted,False,'middle')
path(f'M{base} 139 H{base+16*factor}',rule,.6)
for i,row in enumerate(pairs):
 p=100*int(row['Changed'])/int(row['Eligible'])
 assert round(p,2)==[14.75,6.21,1.60][i]
 y=59+i*32.7
 text(base-7,y+3,row['Pair'],8.85,navy,True,'end')
 rect(base,y-6.5,p*factor,13,rust if p>10 else teal)
 text(base+p*factor+4,y+3,f'{p:.2f}%',8.85,navy,True)
q=base+10*factor
path(f'M{q} 44 V139','white',2.8)
path(f'M{q} 44 V139',navy,1.25,'3,2.1')
text(q,39,'10% cap',8.95,navy,True,'middle')
for start,c,label in [(159,teal,'Review all candidates'),(283,rust,'Ranking required')]:
 rect(start,164,8.3,8.3,c);text(start+12.3,171.35,label,8.65,navy)
a('</g></svg>')
svg=d/'release.svg';svg.write_text('\n'.join(s),encoding='utf8')
subprocess.run(['inkscape',str(svg),'--export-filename='+str(d/'release.pdf')],check=True)
