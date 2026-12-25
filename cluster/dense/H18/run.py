from solver import *
def trial(t):
    s,f=t;dest=Path(f'fits/f{s}_{f:02d}.npz')
    if dest.exists():return
    t0=time.time();H=np.asarray(np.load(f'cache/H{s}.npy',mmap_mode='r'),order='C')
    X=R[np.arange(n)+indexes[f]] if f else R
    L,C,e,nit,rows=embed1(X,s)
    gb=time.time()-t0
    y,a,G,it,polish,J,tr=fit(H,L,cold(s))
    np.savez_compressed(dest,y=y,a=a,G=G,it=it,polish=polish,J=J,tr=tr,nit=nit,rows=rows,C=C,e=e)
    print(s,f,round(gb,3),round(time.time()-t0,3),it,polish,a,J,flush=True)
if __name__=='__main__':
    Path('fits').mkdir(exist_ok=True);compile_native()
    R=dsm();indexes=[None,*fields()]
    with mp.get_context('fork').Pool(int(sys.argv[1])) as pool:
        waiting=set(range(101,111));jobs=[]
        while waiting:
            ready=[s for s in sorted(waiting) if Path(f'cache/ha{s}.npz').exists()]
            for s in ready:
                waiting.remove(s);print('launching',s,flush=True)
                for f in range(21):jobs.append(pool.apply_async(trial,((s,f),)))
            time.sleep(1)
            for job in jobs:
                if job.ready():job.get()
        for job in jobs:job.get()
