from graph import *
def compile_native():
    subprocess.run(['g++','-O3','-march=native','-fopenmp-simd','-ffp-contract=off','-std=c++17','-shared','-fPIC','fast.cpp','-o','cache/fast.so'],check=True)
def fit(H,L,w0,cap=1000):
    p=ct.c_void_p
    lib=ct.CDLL('./cache/fast.so')
    lib.sweep.argtypes=[p,p,ct.c_double,p,p,ct.c_int,ct.c_int,p,p,p]
    a=w0['a'];G=np.require(w0['G'],dtype=float,requirements=['C']);y=w0['y'].copy()-1
    h=np.einsum('ij,ij',H,H);hd=np.einsum('ij,ij',H,L)-h;d=np.einsum('ij,ij',L,L)-h-2*hd
    assert H.flags.c_contiguous and L.flags.c_contiguous and H.dtype==L.dtype==float
    assert H.shape==L.shape==(n,K) and y.shape==(n,) and y.dtype==np.uint8 and y.max()<K
    W=np.empty((n,16));tr=[];oldv=np.inf
    for polish in (0,1):
        for step in range(1,cap+1):
            A=np.zeros((K,K),order='F');C=np.zeros_like(A)
            moved=lib.sweep(H.ctypes.data,L.ctypes.data,a,G.ctypes.data,y.ctypes.data,polish,n,A.ctypes.data,C.ctypes.data,W.ctypes.data)
            assert moved>=0
            def objective():
                return h+2*a*hd+a*a*d+K-2*(G*((1-a)*A+a*C)).sum()
            v1=objective()
            if not polish:
                U,_,V=np.linalg.svd((1-a)*A+a*C,full_matrices=False);G=U@V
                v2=objective()
                if d>0:a=np.clip(((G*(C-A)).sum()-hd)/d,0.,1.)
            else:v2=v1
            v=objective();assert max(v1-oldv,v2-v1,v-v2)<1e-8
            tr.append([polish,step,moved,a,v1,v2,v])
            if moved==0 and (polish or abs(oldv-v)<=1e-8*max(1,oldv)):
                oldv=v;break
            oldv=v
        else:raise ArithmeticError('not converged')
        if not polish:it=step
    del W
    count=np.bincount(y);J=0.
    for start0 in range(0,n,32000):
        r=slice(start0,start0+32000)
        U=((1-a)*H[r]+a*L[r])@G;U[np.arange(len(U)),y[r]]-=1/np.sqrt(count[y[r]])
        J+=np.einsum('ij,ij',U,U)
    assert abs(J-v)<1.e-8*(1+J)
    return y,a,G,it,step,J,np.asarray(tr)
