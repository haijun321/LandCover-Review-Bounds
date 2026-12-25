"""Build the README graphic from the archived gain table using the standard library."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
with (root/'audit/records/bounds.csv').open(encoding='utf8') as f: rows={r['site']:r for r in csv.DictReader(f)}
ink='#102f47';grey='#425f71';teal='#006e67';amber='#a9470a';cloud='#edf3f6'
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="344" viewBox="0 0 1000 344" role="img" aria-labelledby="title desc">','<title id="title">Targeted review gains on labeled pixels and sharp bounds for the full evaluation area</title>','<desc id="desc">In three controlled clustering experiments the observed gains are positive, but each map-wide bound extends below zero.</desc>', '<rect width="1000" height="344" fill="white"/>']
def text(x,y,s,z=18,c=ink,a='start',weight=400):
    out.append(f'<text x="{x}" y="{y}" fill="{c}" font-family="Arial, sans-serif" font-size="{z}" text-anchor="{a}" font-weight="{weight}">{s}</text>')
def line(x,y,u,v,c,w):
    out.append(f'<line x1="{x}" x2="{u}" y1="{y}" y2="{v}" stroke="{c}" stroke-width="{w}"/>')
def x(t): return round(196+6*(t+40),3)
def dot(u,v):
    out.append(f'<circle cx="{u}" cy="{v}" r="8" fill="{amber}" stroke="white" stroke-width="2"/>')
text(21,34,'A gain on labeled pixels can leave the map-wide result unresolved',25,ink,weight=700)
text(22,64,'Priority minus uniform review at the 10% cap, in percentage points',18,grey)
text(22,101,'Clustering',16,grey,weight=700)
line(226,95,264,95,teal,5);text(275,101,'Sharp bounds',17,teal)
dot(449,95);text(466,101,'Labeled pixels',17,amber)
text(773,101,'Observed',16,grey,'middle',700);text(903,101,'Bounds',16,grey,'middle',700)
for t in (-40,-20,0,20,40):
    line(x(t),115,x(t),267,grey if not t else '#dae3e9',1.8 if not t else 1.0)
    text(x(t),289,str(t),16,grey,'middle')
for j,(k,label) in enumerate([('H13J','Houston 2013'),('H18','Houston 2018'),('A7','Augsburg')]):
    y=139+53*j
    text(22,y+6,label,19,ink,weight=700)
    row=rows[k]
    a,b,d=[float(row[s])for s in ('lo','hi','delta')]
    assert a<0<d<b
    line(x(a),y,x(b),y,teal,5)
    for bound in [a,b]:line(x(bound),y-10,x(bound),y+10,teal,3)
    dot(x(d),y)
    text(773,y+6,f'+{d:.2f}',19,amber,'middle',700)
    text(903,y+6,f'[{a:.2f}, {b:.2f}]',18,ink,'middle')
line(22,305,977,305,'#d7e1e6',1)
text(22,331,'The endpoints describe feasible gains under missing labels. They are not confidence limits.',17,grey)
out.append('</svg>')
(root/'figures'/'overview.svg').write_text('\n'.join(out)+'\n',encoding='utf8')
