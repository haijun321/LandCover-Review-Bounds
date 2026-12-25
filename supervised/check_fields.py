from pathlib import Path
import numpy as np
from fit import fields as new_fields,nr,nc,n
def grid(r,c):
    rows=(nr-2)//r;cols=(nc-2)//c
    off=(nr-rows*r)//2,(nc-cols*c)//2
    a,b=np.arange(n)%nr-off[0],np.arange(n)//nr-off[1]
    valid=(a>=0)&(b>=0)&(a<rows*r)&(b<cols*c)
    return valid,np.where(valid,a//r+rows*(b//c),rows*cols).astype(np.int32),rows*cols
def fields():
    rng=np.random.default_rng(20131225)
    for r,c in [(16,16),(14,17)]:
        mask,g,m=grid(r,c)
        for j in range(10):
            d=np.zeros(m+1,np.int16)
            ids=rng.choice(m,int(.5+m*.1),replace=False)
            d[ids]=rng.choice([-nr-1,-1,nr-1,-nr,nr,1-nr,1,nr+1],len(ids))
            yield d[g]
assert len(list(fields()))==len(list(new_fields()))==20 and all(np.array_equal(a,b)for a,b in zip(fields(),new_fields()))
print("20/20 identical displacement arrays")
