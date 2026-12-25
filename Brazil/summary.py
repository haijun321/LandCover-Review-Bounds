"""Default: offline summary check. --raw: verify new raster extracts against the supplied aggregate records."""
from pathlib import Path
from collections import Counter
import csv,sys,io,json,hashlib
import numpy as np
from fetch import cc
folder=Path(__file__).resolve().parent
r=folder/'records'
def reference():
 with open('V.csv',encoding='utf-8') as f:
  return Counter(tuple(int(x[k])for k in ('y','votes','edge','A','B','C','q1','q2'))for x in csv.DictReader(f))
def table(d):
 b=io.StringIO();w=csv.writer(b,lineterminator='\n');w.writerow(('y','votes','edge','A','B','C','q1','q2','n'))
 for k,v in sorted(d.items()):w.writerow((*k,v))
 return b.getvalue()
def analysis():
 hist=np.loadtxt(r/'H.csv',delimiter=',',dtype=np.int64)
 assert hist.shape==(10,10)
 n=hist.sum();k=(n+5)//10
 V=np.loadtxt(r/'ref_counts.csv',skiprows=1,delimiter=',',dtype=np.int64)
 y,votes,edge,A,B,C,q1,q2,w=V.T
 assert np.all((A!=B)==(q1!=0)) and np.all((B!=C)==(q2!=0))
 assert not ((A==y)&(A!=B)&(B==y)&(B!=C)).any()
 sel={'primary':votes>=2,'unanimous':votes==3,'interior':edge==0,'unanimous_interior':(votes==3)&(edge==0)}
 result=io.StringIO();wr=csv.writer(result,lineterminator='\n')
 wr.writerow(('reference','pair','core','V','U','cap','candidates','slots','active','changes_V','old_matches','new_matches','new_errors','corrections','all_other_V_changes','uniform_hits','priority_hits','G','gain_pp','lo_pp','hi_pp','kplus'))
 print('common eligible pixels',n,'changed in both',hist[1:,1:].sum())
 for sn,mask in sel.items():
  weight=w*mask;nv=weight.sum();u=hist.copy();np.add.at(u,(q1,q2),-weight)
  assert u.min()>=0 and u.sum()==n-nv
  tot_n=0
  for ix,(s,t,q,pa) in enumerate(((A,B,q1,'A_B'),(B,C,q2,'B_C'))):
   h=hist.sum(axis=1-ix)
   m=h[1:].sum();slots=min(m,k);p0=slots/m
   # q=0 means unchanged. Codes 1..9 are one plus the old-map eight-neighbor score.
   p=np.zeros(10);remaining=slots
   for j in range(9,0,-1):
    if h[j]:
     step=min(h[j],remaining);p[j]=step/h[j];remaining-=step
   assert remaining==0 and abs(p@h-slots)<1e-6
   change=weight@(s!=t);m0=weight@(s==y);m1=weight@(t==y)
   event=(s==y)&(s!=t);correction=(t==y)&(s!=t)
   N=weight@event;fail=weight@correction;other=change-N-fail
   hits=(weight*event)@p[q];G=hits-p0*N
   assert N>0 and m1-m0==fail-N and other>=0
   assert m<=k and p0==1 and np.all(p[1:][h[1:]>0]==1) and G==0
   # With zero contrasts on all candidates, every completion has exactly zero gain.
   wr.writerow((sn,pa,n,nv,n-nv,k,m,slots,int(m>k),change,m0,m1,N,fail,other,int(p0*N),int(hits),int(G),0,0,0,'inf'))
   tot_n+=N
  print(sn,nv,'events',tot_n,'combined gain and bounds: 0 [0,0] pp')
 return result.getvalue()
if __name__=='__main__':
 if '--raw' in sys.argv:
  assert Path('H.csv').read_bytes()==(r/'H.csv').read_bytes()
  assert table(reference())==(r/'ref_counts.csv').read_text()
  for c in cc:assert json.loads(Path(c+'.json').read_text())==json.loads((r/(c+'.json')).read_text())
 assert analysis()==(r/'summary.csv').read_text()
 print('PASS')
