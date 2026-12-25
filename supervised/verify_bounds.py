"""Independent check of H18 1%/5% priority roots and matched V reranking.
Run after validate.py: python -B experiment/verify_bounds.py CACHE PRED OUT
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

cache, pred, out = map(Path,sys.argv[1:])
summary = pd.read_csv(out/'summary.csv').set_index(['cap_pct','method'])
core = np.s_[8:392,2:1586]
y = np.load(cache/'test.npy')[core]
tr = np.load(cache/'train.npy')[core]
U = (y==0) & (tr==0)
assert y.size==608256 and U.sum()==392586 and (y>0).sum()==213759
uid = np.full(y.shape,-1,np.int32)
uid[U] = np.arange(U.sum())
caps = (1,5)
def load(seed,f):
    with np.load(pred/f'p{seed}_{f:02d}.npz') as data:
        return data['pred']

def priority(scores,budget):
    if budget>=len(scores):
        return np.ones(len(scores))
    cut = np.sort(scores)[-int(np.ceil(budget))]
    above = scores>cut
    tied = scores==cut
    p = above + tied*((budget-above.sum())/tied.sum())
    assert abs(p.sum()-budget)<1e-7
    return p

# Accumulate by (unknown pixel, semantic class), combining repeated fields
# within each seed first. Class names never change within a seed.
N = 0
G = np.zeros(2)
matched = np.zeros(2)
parts = []
for seed in range(101,111):
    orig = load(seed,0)
    a = orig[core]
    windows = sliding_window_view(orig[7:393,1:1587],(3,3))
    score = (windows==a[...,None,None]).sum(axis=(-1,-2))-1
    counts = np.zeros(U.sum(),np.int32)
    diff = np.zeros((2,len(counts)))
    for f in range(1,21):
        changes = (a!=load(seed,f)[core])
        v = changes & (y>0)
        event = a[v]==y[v]
        N += int(event.sum())
        candidates = score[changes]
        test = score[v]
        ids = uid[changes]
        use = ids>=0
        ix = ids[use]
        counts[ix] += 1
        for j,r in enumerate(caps):
            cap = round(y.size*r/100)
            assert len(candidates)>cap and len(test)>0
            rate = cap/len(candidates)
            delta = priority(candidates,cap)-rate
            G[j] += delta[y[changes]>0][event].sum()
            diff[j,ix] += delta[use]
            matched[j] += (priority(test,len(test)*rate)-rate)[event].sum()
    used = np.flatnonzero(counts)
    keys = 20*used + (a[U][used].astype(int)-1)
    parts.append((keys,counts[used],diff[:,used]))

# Compress to observed (location,class) pairs only. With ten starts and
# twenty classes every location also admits at least one zero history.
keys, inverse = np.unique(np.concatenate([p[0] for p in parts]),return_inverse=True)
m = np.bincount(inverse,weights=np.concatenate([p[1] for p in parts]))
pixels, runs, sizes = np.unique(keys//20,return_index=True,return_counts=True)
assert sizes.max()<20 and np.all(m>0)
def extrema(values):
    return (np.minimum(0,np.minimum.reduceat(values,runs)),
            np.maximum(0,np.maximum.reduceat(values,runs)))

print('active unknown locations',len(pixels),'nonzero histories',len(keys),'unknown changed events',int(m.sum()))
for j,r in enumerate(caps):
    row = summary.loc[(r,'priority'),:]
    np.testing.assert_allclose([row.N,row.G],[N,G[j]],rtol=0,atol=1e-7)
    b = np.bincount(inverse,weights=np.concatenate([p[2][j] for p in parts]))
    print(f'{r}% N={N} G={G[j]:.10f} area_pp={100*G[j]/N:.10f} matched_G={matched[j]:.10f} matched_pp={100*matched[j]/N:.10f}')
    for side,key in enumerate(('sharp_lo','sharp_hi')):
        t = row[key]/100
        residual = G[j]-t*N + extrema(b-t*m)[side].sum()
        print(f'{key}={100*t:.10f} pp residual={residual:.10g}')
        assert abs(residual)<1e-6
    lo,hi = extrema(b)
    left = G[j]+lo.sum()
    np.testing.assert_allclose([left,G[j]+hi.sum()],[row.margin_low,row.margin_high],rtol=0,atol=1e-6)
    k = int(row.kplus)
    assert k==row.kplus and 0<k<=len(lo)
    top = np.partition(hi-lo,-k)[-k:]
    at = left+top.sum()
    before = at-top.min()
    print(f'k+={k} margin(k-1)={before:.10f} margin(k)={at:.10f}')
    assert before<=0<at
print('PASS: four sharp endpoint residuals and two strict minimum label thresholds')
