"""Reconstruct non-spatial summaries for Supplementary Note A6.
Requires the archived maps, masks, code, and frozen allocation records.
Writes to a fresh directory only. Run once from the command line with -B.
"""
import sys, os, argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('project',type=Path,help='Archived project root, or provide paths via environment variables')
parser.add_argument('output',type=Path,help='New directory for the reconstructed CSV files')
args=parser.parse_args()
repo=args.project.resolve()
work=args.output.resolve()
work.mkdir(parents=True,exist_ok=False)
src=Path(os.getenv('AUDIT_CODE',repo/'audit2/code'))
dense=Path(os.getenv('DENSE_DIR',repo/'dense'))
hou=Path(os.getenv('HOU_FITS',repo/'newstudy/hou/fits'))
raw=Path(os.getenv('HOU_RAW',repo/'newstudy/houdata/dfc2013.mat'))
sys.path.insert(0,str(src))
from common import np,pd,io,hashlib,lex,site_info,core,alloc,total,linear_sum_assignment
from identify import limits

def opt(A):
    r,c=linear_sum_assignment(A,maximize=True)
    return int(A[r,c].sum())
def ambiguous(A,p):
    v=opt(A)
    for i,j in enumerate(p):
        t=A.copy();t[i,j]=-10**9
        if opt(t)==v:return True
    return False

def summary(scene,rule,G,N,B,M,acc):
    L=limits(G,N,B,M)
    a=G+B.min(axis=1).sum()
    W=np.ptp(B,axis=1)
    cw=np.cumsum(np.sort(W)[::-1])
    assert cw[-1]>-a>=0
    k=1+np.searchsorted(cw,-a,side="right")
    ret=[scene,rule,float(np.mean(acc)*100),int(N),G,G*100/N,*L[:,0],int(k),a,*L[:,4],*L[0,1:3],*L[1,1:3],cw[k-2] if k>1 else 0.,cw[k-1]]
    if rule=='original':
        old=pd.read_csv(src/'records/bounds.csv').set_index('site').loc[scene]
        assert np.allclose(ret[3:10],old[['N','G','delta','lo','hi','minPlus','marginLo']].astype(float),atol=1e-6,rtol=0)
    print(ret,flush=True)
    return ret

def trial(scene):
    groups=['H13','H13R'] if scene=='H13J' else [scene]
    nr,nc,K=site_info(groups[0])
    x=np.load(src/'cache'/groups[0]/'x.npy')
    y=np.load(src/'cache'/groups[0]/'y.npy')
    uv=y<0
    r=np.arange(sum(uv))
    B=np.zeros((2,len(r),K),dtype=np.float64)
    M=np.zeros(B.shape,dtype=np.int16)
    G=np.zeros(2);N=np.zeros(2,dtype=int);acc=[[],[]]
    for group in groups:
        wd=dense/group
        fdir=wd/'fits' if group!='H13' else hou
        if group.startswith('H13'):
            t=io.loadmat(raw,variable_names=['train','test'])
        else:
            t={k:np.load(wd/'cache'/(k+'.npy')) for k in ['train','test']}
        tr,te=[t[k].astype(int).ravel('F')-1 for k in ['train','test']]
        ix=core(nr,nc)[0]
        ti=ix[tr[ix]>=0]
        assert np.array_equal(x,ix[tr[ix]<0]) and np.array_equal(y,te[x])
        tab=pd.read_csv(wd/'results/release.csv.gz')
        T=tab.candidates.values.reshape(200,K,9)
        # De-identified level counts suffice for both buffered and area comparisons.
        # Keep only totals by batch, trial and old-neighborhood score level.
        for protocol in ['release','spatial','buffertrain']:
            sdata=pd.read_csv(wd/f'results/{protocol}.csv.gz')
            assert np.array_equal(T,sdata.candidates.values.reshape(200,K,9))
            freq=sdata.groupby(['seed','field','level'],as_index=False)[['candidates','eligible','events']].sum()
            assert len(freq)==1800
            arr=[freq[col].to_numpy().reshape(200,9) for col in ['candidates','eligible','events']]
            assert np.all(arr[2]<=arr[1]) and np.all(arr[1]<=arr[0])
            assert np.array_equal(freq.seed.values[::9],np.repeat(np.arange(111,121) if group=='H13R' else np.arange(101,111),20))
            assert np.array_equal(freq.field.values[::9],np.tile(np.arange(1,21),10))
            for row,(seed0,field0) in enumerate(zip(freq.seed.values[::9],freq.field.values[::9])):
                # one row per trial, with three blocks of nine small integer counts
                counts.append([group,int(seed0),int(field0),protocol,len(ix),*[int(n) for a in arr for n in a[row]]])
        nd=pd.read_csv(wd/'results/naming.csv')
        for protocol in ['spatial','buffertrain']:
            for zone,zdata in nd.loc[nd.split==protocol].groupby('zone'):
                assert zdata.n_naming.nunique()==1
                namesizes.append([group,protocol,zone,zdata.n_naming.iloc[0]])
        al=np.minimum(1.,int(.1*len(ix)+.5)/np.maximum(1,total(T)))
        ag=alloc(T,al)[:,0,:]
        design=pd.read_csv(wd/'results/design.csv')
        F=pd.read_csv(wd/'results/fits.csv').set_index(['seed','field'])
        def labels(seed,f):
            q=np.load(fdir/f'f{seed}_{f:02d}.npz')['y']
            assert hashlib.sha256(q.tobytes()).hexdigest()==F.loc[(seed,f),'labels_sha256']
            return q.astype(int)
        for seed,sdf in design.groupby('seed'):
            z=labels(seed,0)
            sc=sum((z[x]==z[x+a]).astype(int) for a in [-1,1,nr,-nr,nr-1,nr+1,1-nr,-1-nr])
            A=np.bincount(z[ti]*K+tr[ti],minlength=K*K).reshape(K,K)
            names=[lex(A),K-1-lex(A[:,::-1])]
            assert all(A[np.arange(K),p].sum()==opt(A) for p in names)
            assert (not np.array_equal(*names))==ambiguous(A,names[0])
            b=np.zeros((2,len(x)));m=np.zeros((2,len(x)),dtype=np.int16)
            old=np.array([p[z[x]] for p in names])
            maps.append([scene,group,seed,int(np.any(names[0]!=names[1])),int((A[np.arange(K),names[0]]==0).sum()),int((A[np.arange(K),names[1]]==0).sum()),np.mean(old[0,~uv]!=old[1,~uv])*100,np.mean(old[0,uv]!=old[1,uv])*100,int(sum(~uv)),int(np.sum(old[0]==y)),int(np.sum(old[1]==y))])
            for q,dat in sdf.iterrows():
                j=labels(seed,dat.field)
                C=np.bincount(j*K+z,minlength=K*K).reshape(K,K)
                # C[:,argsort(p)] is the refit-cluster by old *class* matrix.
                # lex() always chooses the ascending lexicographic optimum.
                track=[lex(C[:,np.argsort(p)]) for p in names]
                ch=(old!=np.array([a[j[x]] for a in track]))
                cnt=(ch[0]!=ch[1]).sum()
                assert (dat.tie or cnt==0) and max(ch[0].sum(),ch[1].sum())<=dat.candidates==int(T[q].sum()),(group,seed,dat.field,dat.tie,cnt,ch[0].sum(),ch[1].sum(),dat.candidates)
                if dat.tie:
                    ties.append([scene,group,seed,dat.field,int(cnt),int((ch[0,~uv]!=ch[1,~uv]).sum()),int((ch[0,uv]!=ch[1,uv]).sum())])
                for d in range(2):
                    sel=np.flatnonzero(ch[d])
                    b[d,sel]+=ag[q,sc[sel]]-al[q];m[d,sel]+=1
            cache=np.load(src/f'cache/{group}/s{seed}.npz')
            assert np.array_equal(cache['old'],old[0]) and np.array_equal(m[0],cache['m']) and np.allclose(b[0],cache['b'],atol=1e-9,rtol=0)
            for d in range(2):
                ok=(y==old[d]);acc[d].append(ok.sum()/sum(~uv))
                G[d]+=b[d,ok].sum();N[d]+=m[d,ok].sum()
                B[d,r,old[d,uv]]+=b[d,uv];M[d,r,old[d,uv]]+=m[d,uv]
            print(group,seed,flush=True)
    return [summary(scene,rule,G[i],N[i],B[i],M[i],acc[i]) for i,rule in enumerate(['original','reverse_old_lex'])]
if __name__=='__main__':
    maps=[];ties=[];results=[];counts=[];namesizes=[]
    for site in ['H13J','H18','A7']:
        results.extend(trial(site))
        pd.DataFrame(results,columns='site rule old_acc_V_pct N G gain_V_pp lower_pp upper_pp k_plus margin_min residual_lower residual_upper lower_B lower_M upper_B upper_M sum_w_prev sum_w_k'.split()).to_csv(work/'reverse.csv',index=False)
        pd.DataFrame(maps,columns='site group seed tied zero_original zero_reverse V_changed_pct U_changed_pct V_size V_correct_original V_correct_reverse'.split()).to_csv(work/'reverse_maps.csv',index=False)
        pd.DataFrame(ties,columns='site group seed field change_mask_disagreements V U'.split()).to_csv(work/'reverse_tracking.csv',index=False)
    levels=[f'{kind}_{s}' for kind in ['C','A','E'] for s in range(9)]
    pd.DataFrame(counts,columns=['group','seed','field','protocol','core',*levels]).to_csv(work/'levels.csv',index=False)
    pd.DataFrame(namesizes,columns=['group','protocol','strip','n_naming']).to_csv(work/'strips.csv',index=False)
