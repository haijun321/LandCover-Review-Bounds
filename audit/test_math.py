"""Offline checks. Use python -B test_math.py with the supplied records, no rasters.
These tests check mathematical statements and table consistency, not label accuracy.
"""
from itertools import product
from pathlib import Path
import hashlib
import json
from identify import limits, relax
from support import law
from extra import invert
import numpy as np
import pandas as pd

if not __debug__:
    raise RuntimeError("Use a Python interpreter without -O")
D = Path(__file__).resolve().parent / 'records'
rng = np.random.default_rng(719611)
def eq(a,b):
    np.testing.assert_allclose(a,b,atol=2e-9,rtol=2e-10)

def exhaustive():
    total=0
    for j in range(100):
        n,K=4+j//50,3+j%2
        I=np.arange(n)
        # Three starts per pixel, with old class held fixed for each start.
        old=rng.integers(0,K,(n,3))
        d=rng.integers(0,2,(n,3,4))
        z=rng.integers(-2,3,d.shape)/2
        if j==0: d[:]=0
        val=np.eye(K)[old]
        M=(val*d.sum(-1)[:,:,None]).sum(1).astype(int)
        B=(val*(d*z).sum(-1)[:,:,None]).sum(1)
        G=rng.integers(-6,7)/2; N=4
        C=np.array(list(product(range(K),repeat=n)))
        total+=len(C)
        num=G+B[I,C].sum(1); den=N+M[I,C].sum(1)
        ratio=100*num/den
        L=limits(G,N,B,M)
        eq(L[:,0],[ratio.min(),ratio.max()])
        for x,b,m,_,_ in L:
            assert np.any((num==G+b)&(den==N+m))
            eq(x,100*(G+b)/(N+m))
        # Arbitrary nonempty per-pixel class subsets and optional extra zero class.
        allowed=rng.random(B.shape)>.45
        allowed[I,old[:,0]]=True
        v=ratio[allowed[I,C].all(1)]
        eq(limits(G,N,B,M,dict(enumerate(allowed)))[:,0],[v.min(),v.max()])
        ca=np.array(list(product(range(-1,K),repeat=n)))
        r0=100*(G+np.where(ca<0,0,B[I,ca]).sum(1))/(N+np.where(ca<0,0,M[I,ca]).sum(1))
        eq(limits(G,N,B,M,outside=True)[:,0],[r0.min(),r0.max()])
        a=100*relax(G,N,(z*d).ravel(),d.ravel())
        b=100*relax(G,N,(z*d).sum(-1).ravel(),d.sum(-1).ravel())
        assert np.all(np.diff([a[0],b[0],L[0,0],L[1,0],b[1],a[1]])>=-1e-9)
        for side in [-1,1]:
            h=0 if side==-1 else 1
            u=side*(d*(z-b[h]/100)).sum(-1)
            loss=u.clip(0).sum(1)-(side*(B-b[h]/100*M)).max(1)
            assert np.all(loss>=-1e-10)
            assert (loss.max()<1e-10)==(abs(L[h,0]-b[h])<1e-10)
        # Group completions by every possible observed subset/outcome, including ties.
        t=(j%5-2)/4
        score=num-t*den; f=B-t*M; w=np.ptp(f,axis=1)
        cs=np.r_[0.,np.cumsum(np.sort(w)[::-1])]
        plus=np.full(n+1,-np.inf);minus=-plus
        for seen in product([False,True],repeat=n):
            mask=np.array(seen); k=sum(seen)
            bins=(C[:,mask]@(K**np.arange(k))).astype(int)
            lo=np.full(K**k,np.inf); hi=-lo
            np.minimum.at(lo,bins,score);np.maximum.at(hi,bins,score)
            eq(hi-lo,w[~mask].sum())
            plus[k]=max(plus[k],lo.max());minus[k]=min(minus[k],hi.min())
        eq(plus,score.min()+cs);eq(minus,score.max()-cs)
        for base,vec in [(score.min(),plus),(-score.max(),-minus)]:
            actual=next((k for k,v in enumerate(vec) if v>0),n+1)
            assert actual==np.searchsorted(cs,-base,side='right')
        # Variance per independent draw under every completion, including interior values.
        q=law(w);mid=(f.min(1)+f.max(1))/2
        assert min(q)>=.1/n-1e-14
        eq(q.sum(),1)
        x=f[I,C]-mid
        var=(x*x/q).sum(1)-x.sum(1)**2
        signs=np.array(list(product([-1.,1.],repeat=n)))
        penalty=np.min((signs@w)**2)/4
        eq(var.max(),(w*w/q).sum()/4-penalty)
        # Compare random floor-feasible laws and arbitrary fixed auxiliary centers.
        Q=.1/n+.9*rng.dirichlet(np.ones(n),size=100)
        assert ((w*w/Q).sum(1)/4-penalty>=var.max()-1e-9).all()
        assert ((w/Q).max(1)>=(w/q).max()-1e-9).all()
        e=x-rng.normal(size=n)
        assert ((e*e/q).sum(1)-e.sum(1)**2).max()>=var.max()-1e-9
    print('PASS 100 small frames,',total,'unrestricted completions plus subset and zero-class checks')
    print('PASS nested relaxations, endpoint compatibility, all subset/outcome budgets, exact worst variance, 10000 alternative laws')

def independent_hull(grid,H,E):
    # Enumerate feasible knots and every segment intersection with either boundary.
    xs=[]
    for j,(a,b) in enumerate(zip(grid,grid[1:])):
        if abs(H[j])<=E[j]:xs.append(a)
        for d in (H-E,H+E):
            if d[j]*d[j+1]<0:
                xs.append((a*d[j+1]-b*d[j])/(d[j+1]-d[j]))
    if abs(H[-1])<=E[-1]:xs.append(grid[-1])
    return (min(xs),max(xs)) if xs else (np.inf,-np.inf)

def inversion_test():
    for _ in range(20):
        grid=np.sort(rng.uniform(-1,1,size=rng.integers(2,7)))
        E=rng.random(len(grid));H=rng.normal(size=(100,len(grid)))
        H[:5]=np.array([E,-E,E+1,E-2,E*0])
        eq(np.array(invert(grid,H,E)).T,[independent_hull(grid,h,E) for h in H])
    print('PASS 2000 synthetic inverse sets checked by boundary intersections (outer hulls, empty and nonempty)')

def tables():
    B=pd.read_csv(D/'bounds.csv').set_index('site')
    for s,r in B.iterrows():
        assert r.evLo<=r.stLo<=r.lo<=r.hi<=r.stHi<=r.evHi
        assert r.valLo<=r.lo+1e-8 and r.valHi>=r.hi-1e-8
        eq([r.lo,r.hi],100*(r.G+np.array([r.loB,r.hiB]))/(r.N+np.array([r.loM,r.hiM])))
        eq(r.W,r.marginHi-r.marginLo)
        eq(r.reduction_ev,100*(1-(r.hi-r.lo)/(r.evHi-r.evLo)))
        eq(r.reduction_st,100*(1-(r.hi-r.lo)/(r.stHi-r.stLo)))
        sites=['H13','H13R'] if s=='H13J' else [s]
        rows=pd.concat([pd.read_csv(D/(x+'_check.csv')) for x in sites])
        eq([r.G,r.N],[rows.G.sum(),rows.N.sum()])
        C=pd.concat([pd.read_csv(D/(x+'_events.csv')) for x in sites])
        eq(C.groupby(['seed','field']).n.sum().reindex(rows.set_index(['seed','field']).index,fill_value=0),rows.changes)
        for sign,pt in [(-1,r.evLo/100),(1,r.evHi/100)]:
            eq(sign*(r.G-r.N*pt)+((sign*(C.contrast-pt)).clip(lower=0)*C.n).sum(),0)
    T=pd.read_csv(D/'budget.csv')
    for s,A in T.groupby('site'):
        assert A.minPlus.is_monotonic_increasing and A.minMinus.is_monotonic_decreasing
        q=A[A.targetPP==0].iloc[0]
        eq(q[['minPlus','minMinus']].to_numpy(float),B.loc[s,['minPlus','minMinus']].to_numpy(float))
    print('PASS 5 rows of witness and relaxation checks, 800 refit counts, 21 target budgets')
    A=pd.read_csv(D/'replicates.csv.gz');S=pd.read_csv(D/'design.csv')
    assert len(A)==27000 and len(S)==27
    for v in S.itertuples():
        a=A[(A.site==v.site)&(A.design==v.design)&(A.draws==v.draws)]
        G=v.G;N=v.N
        assert len(a)==1000 and np.array_equal(a.rep,np.arange(1,1001))
        eq(a.scaled,100*a.Ghat/N)
        eq(a.ratio,np.where(a.Nhat>0,100*a.Ghat/a.Nhat,np.nan))
        eq([v.empiricalSD,v.bias,v.ratioRMSE],[a.scaled.std(),a.scaled.mean()-100*G/N,np.nanmean((a.ratio-100*G/N)**2)**.5])
        eps=v.halfWidth*N/100
        assert np.array_equal(a.covered,abs(a.Ghat-G)<=eps)
        assert np.array_equal(a.positive,a.Ghat>eps)
        eq([v.coverage,v.certPositive],[a.covered.mean(),a.positive.mean()])
    print('PASS 27 design cells and 27000 replicate records. Empirical SD, ratio RMSE, coverage and sign.')
if __name__=='__main__':
    exhaustive()
    inversion_test()
    tables()
