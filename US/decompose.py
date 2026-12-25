"""Verify both ways of computing the Table S19 US contrast from score counts."""
from pathlib import Path
import csv
from fractions import Fraction as F
import sys
folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
rows=list(csv.DictReader((folder/'levels.csv').open()))
h=[int(r['candidates']) for r in rows]
e=[int(r['V_events']) for r in rows]
v=[int(r['V_changed']) for r in rows]
def probs(k,h):
 return [max(0,min(1,F(k-sum(h[j+1:]),x))) if x else 0 for j,x in enumerate(h)]
def mean(p,w):return sum(a*b for a,b in zip(p,w))/sum(w)
k=62500000
u=F(k,sum(h));p=probs(k,h)
pc=mean(p,v);pe=mean(p,e);pm=probs(u*sum(v),v)
assert sum(h)==92184917 and sum(v)==84 and sum(e)==16
assert mean(pm,v)==u and mean(p,h)*sum(h)==k
assert (pe-pc)+(pc-u)==pe-u
for name,val in [('priority concentration within observed changes',pe-pc),('allocation shift at observed changes',pc-u),('primary',pe-u),('matched reranking',mean(pm,e)-u)]:
 print(name,'(pp)',float(100*val))
assert round(float(100*(pe-u)),4)==-.7776 and round(float(100*(mean(pm,e)-u)),4)==.8489
