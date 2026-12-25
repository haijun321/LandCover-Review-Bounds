"""Read-only independent H18 audit. Run after scoring: python validate.py CACHE PRED OUT"""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
import pandas as pd

cache, pred, out = map(Path, sys.argv[1:])
seeds = range(101, 111)
fractions = (1, 5, 10, 20)
methods = ('priority', 'disagree')
pairs = [(s, f) for s in seeds for f in range(21)]
core = np.s_[8:392, 2:1586]

def require(ok, where):
    if not ok:
        raise ValueError(str(where))

def check(a, b, key):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float),
                               rtol=1e-12, atol=1e-7, equal_nan=False, err_msg=str(key))

def table(path, keys, expected):
    data = pd.read_csv(path).set_index(keys, verify_integrity=True)
    require(set(data.index) == set(expected), path)
    return data

# Gate access to V on a full, hashed prediction archive and complete score outputs.
runs = table(pred/'runs.csv', ['seed','field'], pairs)
acc = table(out/'accuracy.csv', ['seed','field'], pairs)
trials = table(out/'trials.csv', ['seed','field','cap_pct'],
               [(s,f,r) for s,f in pairs if f for r in fractions])
summary = table(out/'summary.csv', ['cap_pct','method'], [(r,m) for r in fractions for m in methods])
with np.load(out/'confusion.npz') as archive:
    hist = archive['hist']
require(hist.shape == (210,20,20), 'confusion archive')
offsets = runs.offset_sha256.unstack('seed')
require(offsets.nunique(axis=1).eq(1).all() and offsets[101].nunique() == 21, 'offsets')
maps = {}
for s,f in pairs:
    with np.load(pred/f'p{s}_{f:02d}.npz') as archive:
        z = archive['pred']
    require(z.shape == (400,1589) and z.dtype == np.uint8 and 1 <= z.min() <= z.max() <= 20, (s,f))
    require(sha256(z.tobytes()).hexdigest() == runs.loc[(s,f),'prediction_sha256'], (s,f,'hash'))
    maps[s,f] = z

def labels(name, fingerprint):
    p = cache/(name+'.npy')
    require(sha256(p.read_bytes()).hexdigest() == fingerprint, name)
    return np.load(p)[core].astype(int)

train = labels('train','4fed6d54810a3103f3a99087ea3d0becbb9487ccd609322e560d11727d11911d')
y = labels('test','21d8b363338d1db72bbe770d375656cafe608675b61d03785393b948a10bb4ce')
v = y > 0
u = (train == 0) & ~v
require(not train[v].any() and (y.size,v.sum(),u.sum()) == (608256,213759,392586), 'split')
# Longest run of equal labels after sorting the ten initial predictions.
sorted_old = np.sort([maps[s,0][core] for s in seeds], axis=0)
length = longest = np.ones(y.shape, dtype=np.uint8)
for a,b in zip(sorted_old,sorted_old[1:]):
    length = 1 + length*(a == b)
    longest = np.maximum(length, longest)
disagreement = 10 - longest

def allocation(scores, k):
    if k == len(scores):
        return np.ones(k)
    # k-th largest score and uniform inclusion at the cutoff, with no histogram.
    cut = np.partition(scores, -k)[-k]
    higher = scores > cut
    ties = scores == cut
    return higher + ties*((k-higher.sum())/ties.sum())

dr,dc = np.indices((3,3)).reshape(2,9) - 1
metrics, rows = [], []
for index,(s,f) in enumerate(pairs):
    a, b = maps[s,0][core], maps[s,f][core]
    cm = np.zeros((20,20), dtype=np.int64)
    np.add.at(cm, (y[v]-1,b[v]-1), 1)
    np.testing.assert_array_equal(cm, hist[index], err_msg=str((s,f)))
    recall = 100*cm.diagonal()/cm.sum(axis=1)
    n = int(v.sum())
    expected = (cm.sum(axis=0)/n) @ cm.sum(axis=1)
    stats = [100*np.mean(b[v] == y[v]), (cm.trace()-expected)/(n-expected), recall.mean(), *recall]
    check(stats, acc.loc[(s,f),:], (s,f,'accuracy'))
    metrics.append(stats)
    if not f:
        continue
    rr,cc = np.nonzero(a != b)
    C = len(rr)
    neighbors = maps[s,0][rr[:,None]+8+dr, cc[:,None]+2+dc]
    agreement = np.count_nonzero(neighbors == a[rr,cc,None], axis=1) - 1
    known = v[rr,cc]
    errors = v & (a == y) & (b != y)
    hits = errors[rr,cc]
    for r in fractions:
        cap = (608256*r+50)//100
        k = min(C,cap)
        weights = [np.full(C, k/max(C,1)), allocation(agreement,k), allocation(disagreement[rr,cc],k)]
        check([w.sum() for w in weights], [k]*3, (s,f,r,'capacity'))
        row = [cap,C,k,C>cap,known.sum(),u[rr,cc].sum(),errors.sum(),
               *[w[known].sum() for w in weights], *[w[hits].sum() for w in weights]]
        check(row, trials.loc[(s,f,r),:], (s,f,r,'allocation'))
        rows.append([r,*row])

for old, name in [(True,'old'),(False,'refit')]:
    mask = np.array([f == 0 for s,f in pairs]) == old
    mean = np.mean(np.asarray(metrics)[mask],axis=0)
    check(mean, acc.loc[(acc.index.get_level_values('field') == 0) == old].mean(), name)
    print(name,'mean OA_pct, kappa, AA_pct', *mean[:3])

rows = np.asarray(rows)
for r in fractions:
    block = rows[rows[:,0] == r]
    cap,candidates,slots,active = block[0,1],block[:,2],block[:,3].sum(),block[:,4].sum()
    N, uniform = block[:,7].sum(), block[:,11].sum()
    for j,method in enumerate(methods):
        ranked = block[:,12+j].sum()
        G = (block[:,12+j]-block[:,11]).sum()
        reported = summary.loc[(r,method),:]
        values = [cap,active,candidates.min(),np.median(candidates),candidates.max(),slots,N,G,
                  100*G/N,100*uniform/N,100*ranked/N]
        check(values, reported['cap active min_C med_C max_C slots N G gain_pp coverage_uniform coverage_ranked'.split()], (r,method))
        if not active:
            check([uniform,ranked],[N,N],(r,method,'saturation'))
            check(reported['occ_lo occ_hi start_lo start_hi sharp_lo sharp_hi margin_low margin_high'.split()],np.zeros(8),(r,method,'bounds'))
            require(np.isposinf(reported.kplus), (r,method,'kplus'))
        print(r,method,'cap active min_C med_C max_C slots N G gain_pp', *values[:9])
print('PASS: 210 hashes and confusion matrices, 800 trial budgets, 8 policy summaries')
