"""Bisection and strict-budget checks from a local audit/cache built with extract.py.
Writes only aggregate trace tables to a NEW folder. Run without -O.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
if not __debug__:
    raise RuntimeError("Do not use Python -O")
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("cache",type=Path,help="Directory containing H13, H13R, H18, A7")
ap.add_argument("output",type=Path,help="A new directory")
args=ap.parse_args()
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"audit"))
import support
support.cache=args.cache.resolve()
args.output.mkdir(exist_ok=False,parents=True)
def read(name):
    with (root/'audit'/'records'/name).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))
def write(name,rows):
    with (args.output/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def close(x,y,tol=1e-6):
    assert abs(x-float(y))<tol,(x,y)
def collect(s):
    _,y,b,m=support.load(s)
    r=np.flatnonzero(y>=0)
    return float(b[r,y[r]].sum()),int(m[r,y[r]].sum()),b[y<0],m[y<0]
trace=[];cert=[]
for s in ('H13J','H18','A7'):
    ref=next(x for x in read('bounds.csv') if x['site']==s)
    G,N,B,M=collect(s)
    close(G,ref['G']);close(N,ref['N'])
    assert N>0 and len(M)==int(ref['unknown'])
    assert np.all(abs(B)<=M+1e-8)
    I=np.arange(len(M))
    for side,ext in [('lo',np.argmin),('hi',np.argmax)]:
        left,right=-1.,1.
        # Every completion has slope <= -N, so the envelope is strictly decreasing.
        for step in range(48):
            t=(left+right)/2
            j=ext(B-t*M,axis=1)
            db,dm=float(B[I,j].sum()),int(M[I,j].sum())
            h=G+db-t*(N+dm)
            trace.append(dict(site=s,side=side,step=step,threshold=t,selected_B=db,
                              selected_M=dm,margin=h))
            if h>0:left=t
            else:right=t
        close(50*(left+right),ref[side],1e-8)
        print(s,side,50*(left+right),'pp',flush=True)
    for r in read('budget.csv'):
        if r['site']!=s: continue
        t=float(r['targetPP'])/100
        z=B-t*M
        a,h=z.min(axis=1),z.max(axis=1)
        L=G-t*N+float(a.sum());U=G-t*N+float(h.sum())
        close(L,r['marginLo']);close(U,r['marginHi'])
        # Long-double accumulation and an explicit strict crossing test.
        prefix=np.r_[np.longdouble(0),np.cumsum(np.sort(h-a)[::-1],dtype=np.longdouble)]
        for field,margin in [('minPlus',L),('minMinus',-U)]:
            passed=np.flatnonzero(margin+prefix>0)
            assert len(passed)>0, "These archived thresholds are finite."
            k=int(passed[0])
            assert k>0 and k==int(r[field]),(s,field,k,r[field])
            cert.append(dict(site=s,targetPP=r['targetPP'],direction=field,base=margin,
                             k=k,prefix_prev=float(prefix[k-1]),prefix_k=float(prefix[k]),
                             margin_prev=float(margin+prefix[k-1]),margin_k=float(margin+prefix[k])))
    del B,M,z
write('roots.csv',trace);write('thresholds.csv',cert)
print('PASS',len(trace),'aggregate root steps and',len(cert),'adjacent budget checks')
