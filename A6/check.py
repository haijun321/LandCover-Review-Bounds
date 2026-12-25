"""Offline check of A6 from anonymized aggregate records. Only NumPy is required."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv
from pathlib import Path
import numpy as np

def read_csv(name):
    with (root/(name+'.csv')).open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f))

def equal(x,y,tolerance=1e-7):
    np.testing.assert_allclose(x,y,rtol=0,atol=tolerance)

def weights():
    # The same stream as in the original hou_diag/analyze.py. Each draw
    # selects ten starts and ten fields independently within each grid.
    mod=2**31-1
    q=mod//10
    t=73021
    v=[]
    while len(v)<150000:
        t=(16807*t)%mod
        if t<=10*q:
            v.append((t-1)//q)
    bins=np.array([np.bincount(k,minlength=10) for k in np.array(v).reshape(-1,10)])
    blocks=bins.reshape(5000,3,10)
    W=(blocks[:,0,:,None]*blocks[:,1:,:].reshape(-1,1,20)).reshape(-1,200)
    equal(W.sum(1),np.full(5000,200))
    return W

def probability(h,u):
    above=h[:,::-1].cumsum(1)[:,::-1]-h
    budget=u*h.sum(1)
    p=np.clip((budget[:,None]-above)/np.maximum(h,1),0,1)
    equal((p*h).sum(1),budget)
    return p

def scores(rows,protocol):
    assert len(rows)==200
    first=int(rows[0]['seed'])
    equal([int(t['seed']) for t in rows],np.repeat(np.arange(first,first+10),20))
    equal([int(t['field']) for t in rows],np.tile(np.arange(1,21),10))
    C,A,E=[np.array([[int(t[f'{k}_{i}']) for i in range(9)] for t in rows]) for k in ('C','A','E')]
    assert np.all(E>=0) and np.all(E<=A) and np.all(A<=C)
    cap=np.array([int(.1*int(t['core'])+.5) for t in rows])
    count=C.sum(1)
    u=np.minimum(1,cap/np.maximum(count,1))
    p=probability(C if protocol=='release' else A,u)
    n=E.sum(1)
    g=(p*A).sum(1)/np.maximum(1,A.sum(1))
    return np.stack([n,u*n,(p*E).sum(1),n*(g-u),((p-g[:,None])*E).sum(1),count>cap],axis=1)

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory',nargs='?',type=Path,default=Path(__file__).resolve().parent/'data')
root=parser.parse_args().directory
if not __debug__:
    raise RuntimeError('Run without -O so that checks are active.')
scenes=['H13J','H18','A7']
batches=['H13','H13R','H18','A7']
maps=read_csv('reverse_maps')
track=read_csv('reverse_tracking')
table=read_csv('reverse')
assert len(maps)==40 and len(track)==12 and len(table)==6
assert all(int(r['zero_original'])>=1 for r in maps)
assert all(t['site']=='H13J' for t in track)
assert sum(int(t['change_mask_disagreements'])>0 for t in track)==4
assert sum(int(t['U']) for t in track)==16 and sum(int(t['V']) for t in track)==0
print('PASS tracking: 4/12 ties changed the indicator on 16 occurrences, all in U.')
published=[
 [306070,13.312,-29.124,40.490,171633],[306935,13.474,-28.990,40.802,171016],
 [321138,6.410,-27.501,22.510,47407],[321146,6.409,-27.502,22.508,47409],
 [447672,2.065,-15.040,16.223,10269],[448195,2.034,-15.093,16.268,10261]]
for s,scene in enumerate(scenes):
    ds=[t for t in maps if t['site']==scene]
    ties=sum(int(t['tied']) for t in ds)
    assert [ties,len(ds)]==[[20,20],[10,10],[8,10]][s]
    for j,rule in enumerate(['original','reverse_old_lex']):
        t=table[2*s+j]
        assert t['site']==scene and t['rule']==rule
        key='V_correct_reverse' if j else 'V_correct_original'
        acc=100*np.mean([int(a[key])/int(a['V_size']) for a in ds])
        equal(acc,float(t['old_acc_V_pct']))
        if not j:
            equal(round(float(acc),2),[34.01,19.71,28.16][s])
        G,N=float(t['G']),int(t['N'])
        pp=100*G/N
        equal(pp,float(t['gain_V_pp']))
        ends=[]
        for side in ['lower','upper']:
            value=100*(G+float(t[side+'_B']))/(N+float(t[side+'_M']))
            equal(value,float(t[side+'_pp']))
            assert abs(float(t['residual_'+side]))<1e-6
            ends.append(value)
        a=float(t['margin_min'])
        k=int(t['k_plus'])
        assert a+float(t['sum_w_prev'])<=0<a+float(t['sum_w_k'])
        equal(np.round([N,pp,*ends,k],3),published[2*s+j])
        print(f'PASS {scene}, {rule}: tied {ties}/{len(ds)}, accuracy {acc:.2f}%, N {N}, '
              f'gain {pp:.3f} pp, endpoints [{ends[0]:.3f},{ends[1]:.3f}], k+ {k}')
W=weights()
strips=read_csv('strips')
levels=read_csv('levels')
assert len(strips)==40 and len(levels)==2400
expected=[
 [[1.85,-1.36,4.44],[.37,-4.65,4.03]],
 [[-.50,-1.91,.81],[-1.73,-5.27,.91]],
 [[2.56,-.35,5.01],[1.62,-1.26,4.54]],
 [[-.80,-2.69,.83],[-2.69,-7.13,.47]]]
release={}
for idx,batch in enumerate(batches):
    for j,proto in enumerate(['spatial','buffertrain','release']):
        arr=[t for t in levels if t['protocol']==proto and t['group']==batch]
        matrix=scores(arr,proto)
        if proto=='release':
            release[batch]=matrix
            continue
        sizes=[int(t['n_naming']) for t in strips if t['protocol']==proto and t['group']==batch]
        assert len(sizes)==5
        if batch=='H18':
            equal([min(sizes),max(sizes)],[[155307,174834],[1232,1689]][j])
        n,U,P=matrix[:,:3].T
        assert np.all(W@n>0)
        bs=100*(W@(P-U))/(W@n)
        q=np.array([100*(P-U).sum()/n.sum(),*np.quantile(bs,[.025,.975])])
        equal(np.round(q,2),expected[idx][j])
        print(f'PASS {batch}, {proto}: {min(sizes)}-{max(sizes)} labels, '
              f'matched {q[0]:.2f} [{q[1]:.2f},{q[2]:.2f}] pp')
release['H13J']=np.concatenate([release['H13'],release['H13R']])
reference=[[201,37.09,50.41,13.312,11.652,1.660],[31,73.24,79.65,6.410,2.837,3.574],[88,50.61,52.68,2.065,2.547,-.482]]
for s,site in enumerate(scenes):
    n,U,P,shift,within,exceed=release[site].T
    equal(shift+within,P-U)
    N=n.sum()
    equal([N,(P-U).sum()],[int(table[2*s]['N']),float(table[2*s]['G'])])
    q=np.array([U.sum(),P.sum(),(P-U).sum(),shift.sum(),within.sum()])*100/N
    equal([exceed.sum(),*np.round(q[:2],2),*np.round(q[2:],3)],reference[s])
    print(f'PASS {site}: {int(exceed.sum())}/{len(n)} over capacity, '
          f'{q[0]:.2f}% to {q[1]:.2f}%, gain {q[2]:.3f}, shift {q[3]:.3f}, within {q[4]:.3f} pp')
print('PASS A6 aggregate checks. Endpoint optimality, sorted widths and raw labels require the source archive.')
