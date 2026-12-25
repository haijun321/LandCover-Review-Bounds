from hsi import *
nr,nc=349,1905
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
def embed1(data,seed):
    # Weighted 1-dimensional Lloyd by binary searches at consecutive midpoints.
    X=(data-data.mean())/data.std(ddof=1)
    rows=start(X[:,None],seed+1000)
    u,inv,cnt=np.unique(X,return_inverse=True,return_counts=True)
    C=X[rows].copy();order=C.argsort()
    sums=np.r_[0.,(u*cnt).cumsum()];cts=np.r_[0,cnt.cumsum()]
    last=None
    for it in range(1,2001):
        edges=np.r_[0,u.searchsorted((C[order[:-1]]+C[order[1:]])*.5),len(u)]
        if np.array_equal(edges,last):break
        cnt0=np.diff(cts[edges]);assert cnt0.min()>0
        C[order]=np.diff(sums[edges])/cnt0;last=edges
    else:raise ArithmeticError('Lloyd')
    assert np.allclose(np.diff(sums[edges])/cnt0,C[order],rtol=0,atol=1e-12)
    # In one dimension the closest six are contiguous in sorted order.
    # A six-anchor window starts at j+1 after midpoint of anchors j and j+6.
    begin=np.searchsorted((C[order[:-6]]+C[order[6:]])*.5,u)
    cand=order[begin[:,None]+np.arange(6)]
    q=np.take_along_axis(cand,np.argsort((u[:,None]-C[cand])**2,axis=1,kind='stable'),axis=1)
    assert np.array_equal(q[:,0],np.repeat(order,np.diff(edges)))
    x=(u[:,None]-C[q])**2;w=x[:,5:]-x[:,:5];w/=w.sum(1)[:,None]
    ids=q[:,:5];deg=np.bincount(ids.ravel(),(w*cnt[:,None]).ravel(),minlength=36)
    assert deg.min()>0
    T=sp.csr_matrix(((w/np.sqrt(deg[ids])).ravel(),ids.ravel(),np.arange(0,5*len(u)+1,5)),shape=(len(u),36))
    G=(T.T@sp.diags(cnt.astype(float))@T).toarray();v,U=np.linalg.eigh((G+G.T)/2);e=v[::-1]
    assert e[14]>1.e-9
    F=(T@(U[:,::-1][:,:K]/np.sqrt(e[:K])))[inv]
    F*=np.sign(F[np.argmax(np.abs(F),axis=0),np.arange(K)])
    assert np.linalg.norm(F.T@F-np.eye(K))<1.e-6
    return F,C,e,it,rows
def cold(seed):
    rng=np.random.default_rng(seed+2000)
    Q,R=np.linalg.qr(rng.standard_normal((K,K)));Q*=np.sign(np.diag(R))
    return dict(a=.5,G=Q,y=rng.integers(1,K+1,size=n,dtype=np.uint8))
def dsm():
    return io.loadmat(raw,variable_names=['data_lidar'])['data_lidar'].ravel(order='F').astype(float)
if __name__=='__main__':
    t=time.time()
    d=dsm();print(d.shape,np.unique(d).size,grid(16,16)[-1],grid(14,17)[-1],flush=True)
    for j,v in enumerate([np.zeros(n,dtype=int),*fields()]):
        t=time.time();F,C,e,it,rows=embed1(d[np.arange(n)+v],101)
        print(j,it,e[14],time.time()-t,flush=True)
