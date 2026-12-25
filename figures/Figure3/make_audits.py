"""Redraw the 1024-draw experiments from the archived aggregate records.
Run with Python 3.10+ and Inkscape on PATH. The font family is Lato.
All coordinates are in typographic points. Both outputs are vector files.
"""
from pathlib import Path
import csv, subprocess, statistics, html
D=Path(__file__).resolve().parent
def read(f):
    with (D/f).open(newline='') as stream:return list(csv.DictReader(stream))
draws=read('design.csv')
splits=read('resplit.csv')
frames=['H13J','H18','A7']
names=['H13','H18','AUG']
desc=['Uniform','Count','Zero','Endpoints','Triangle']
methods=['Uniform','Count','Width','Band','Triangle']
A=[];B=[]
for s in frames:
    a=[];b=[]
    for m in methods:
        if m in methods[:3]:
            r=[row for row in draws if row['site']==s and row['design']==m and row['draws']=='1024']
            assert len(r)==1
            a.append(float(r[0]['empiricalSD']))
        r=[row for row in splits if row['site']==s and row['design']==m]
        assert len(r)==10 and sorted([int(row['split']) for row in r])==list(range(1,11))
        b.append(statistics.fmean(float(row['width']) for row in r))
    A.append(a);B.append(b)
assert [[round(x,3) for x in a] for a in A]==[[.574,.561,.516],[2.150,1.636,1.300],[1.537,1.053,.915]]
assert [[round(x,2) for x in b] for b in B]==[[13.85,10.84,25.81,4.25,5.49],[62.13,41.14,62.13,15.05,13.74],[48.09,19.17,52.54,8.52,8.16]]
navy,teal,rust,grey,blue='#122E46','#00776F','#B14911','#A3B8C4','#477190'
ink,muted,grid,rule='#142D43','#435F73','#DCE6EC','#AFC4CE'
fills=[grey,blue,rust,teal,navy]
W=136*72/25.4; H=216
lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="136mm" height="{H*25.4/72:.5f}mm" viewBox="0 0 {W:.5f} {H}">','<title>Verification designs under two sampling protocols</title>','<desc>For three test frames, the Zero design gives the lowest scaled standard deviation of estimated net hits. The Endpoints or Triangle design gives the narrowest mean interval for the coverage gain.</desc>']
def text(x,y,s,fs=8.5,anchor='start',weight=400,fill=ink):
    lines.append(f'<text x="{x:.4f}" y="{y:.4f}" font-family="Lato" font-size="{fs}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{html.escape(s)}</text>')
def line(x,y,a,b,c=grid,w=.5):
    lines.append(f'<path d="M{x:.4f} {y:.4f} L{a:.4f} {b:.4f}" style="fill:none;stroke:{c};stroke-width:{w}"/>')
def rect(x,y,w,h,c):
    lines.append(f'<rect x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" fill="{c}"/>')
def begin(title):lines.append(f'<g id="{title}">')
def end():lines.append('</g>')
rect(0,0,W,H,'#FFFFFF')
line(174,1,174,H-1,rule,.62)
for j,values in enumerate([A,B]):
    begin(['scaled_sd','mean_width'][j])
    xt=[3,182][j]
    text(xt,10,['(a)  Net hits on the full test frame','(b)  Gain with 20% of test labels known'][j],9.85,weight=700)
    text(xt,22,['Scaled empirical SD (pp)','Mean 95% interval width (pp)'][j],8.9,fill=muted)
    x0,x1= [(42,167),(195,W-1)][j]
    n=[3,5][j];dx=(x1-x0)/n
    ymax=[2.4,70][j]; bw=[24,23][j]
    for k in range(n):
        text(x0+(k+.5)*dx,37,desc[k],8.5,'middle',700,[ink,ink,rust,teal,ink][k])
    ticks=[[0,1,2],[0,30,60]][j]
    for i,(name,row) in enumerate(zip(names,values)):
        begin(['sd','interval'][j]+'_'+name)
        base=92.5+59*i; bh=46
        if not j: text(1,base-bh*.45+2.9,name,9.25,'start',700)
        for t in ticks:
            y=base-t/ymax*bh
            line(x0,y,x1,y,rule if t==0 else grid,.62 if t==0 else .42)
            text(x0-4,y+2.63,str(t),8.2,'end',400,muted)
        for k,v in enumerate(row):
            mid=x0+(k+.5)*dx
            height=bh*v/ymax
            rect(mid-.5*bw,base-height,bw,height,fills[k])
            s=format(v,['.3f','.2f'][j])
            rect(mid-12,base-height-10,24,8.7,'#FFFFFF')
            text(mid,base-height-2.6,s,8.7,'middle',700 if v==min(row) else 400,fills[k] if v==min(row) else ink)
        end()
    end()
lines.append('</svg>')
(D/'audits.svg').write_text('\n'.join(lines)+'\n')
subprocess.run(['inkscape',str(D/'audits.svg'),'--export-type=pdf','--export-filename='+str(D/'audits.pdf')],check=True)
