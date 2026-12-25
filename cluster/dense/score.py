from common import *
def scenarios(site):
 nr,nc,K=site_info(site);n=nr*nc;wd=root/site
 out=wd/'results';out.mkdir(parents=True,exist_ok=True)
 if site in ('H13','H13R'):
  src=Path(os.environ.get('HOU_RAW',root.parent/'newstudy/houdata/dfc2013.mat'))
  t=io.loadmat(src,variable_names=['train','test'])
  fits=wd/'fits' if site=='H13R' else Path(os.environ.get('HOU_FITS',root.parent/'newstudy/hou/fits'))
 else:
  t={k:np.load(wd/'cache'/f'{k}.npy') for k in ['train','test']}
  fits=wd/'fits'
 tr,te=[t[k].astype(int).ravel(order='F')-1 for k in ('train','test')]
 assert not ((tr>=0)&(te>=0)).any()
 gt=np.maximum(tr,te);ix,v,c=core(nr,nc)
 ti=ix[tr[ix]>=0];vi=ix[te[ix]>=0];ai=ix[gt[ix]>=0]
 x=np.arange(n)//nr-v;fold=x*5//c
 def table(a,b):return np.bincount(a*K+b,minlength=K*K).reshape(K,K)
 print(site,len(ix),len(ti),len(vi),len(ai),flush=True)
 stats=[];naming=[];audit=[];hist={k:[] for k in ['release','spatial','buffertrain','pooled']}
 screen=np.zeros(n,int)
 start=111 if site=='H13R' else 101
 for seed in range(start,start+10):
  def get(f):
   d=np.load(fits/f'f{seed}_{f:02d}.npz');z=d['y'].astype(int)
   assert len(z)==n and np.unique(z).size==K and z.min()==0 and z.max()==K-1
   a=d['tr'];assert len(a)>0 and a[-1,0]==1 and a[-1,2]==0 and np.diff(a[:,6]).max()<1.e-8
   audit.append([seed,f,int(d['it']),int(d['polish']),float(d['J']),float(d['a']),hashlib.sha256(d['y'].tobytes()).hexdigest()])
   return z
  z=get(0);b=np.zeros(n,int)
  for sh in [-nr-1,-nr,-nr+1,-1,1,nr-1,nr,nr+1]:b[ix]+=z[ix]==z[ix+sh]
  name={}
  for key in hist:
   jj=vi if key!='pooled' else ai
   groups=[]
   for w in (range(5) if key in ['spatial','buffertrain'] else [-1]):
    u=ti if key in ['release','buffertrain'] else ai
    if w!=-1:
     left=(w*c+4)//5;right=((w+1)*c+4)//5
     u=u[(x[u]<left-16)|(x[u]>=right+16)]
    idx=jj if w==-1 else jj[fold[jj]==w]
    if key!='pooled':assert not np.intersect1d(idx,u).size
    nm=lex(table(z[u],gt[u]));ok=nm[z[idx]]==gt[idx]
    groups.append((idx,nm,ok))
    naming.append([seed,key,w,len(u),np.unique(gt[u]).size,np.unique(z[u]).size,len(idx),np.sum(ok)])
   assert sum(len(o[0]) for o in groups)==len(jj)
   name[key]=groups
  for f in range(1,21):
   j=get(f);m=table(j,z);p=lex(m);best=m[np.arange(K),p].sum()
   relaxed=np.zeros(K,bool)
   for a in range(K):
    mm=m.copy();mm[a,p[a]]=-n-1
    ii,jj=linear_sum_assignment(-mm);relaxed[a]=mm[ii,jj].sum()==best
   ixC=ix[relaxed[j[ix]]|(p[j[ix]]!=z[ix])];T=count(z,b,ixC,K)
   stats.append((seed,f,len(ix),len(ti),len(vi),len(ixC),int(relaxed.any())))
   for key,groups in name.items():
    R=np.zeros_like(T);E=R.copy()
    for idx,nm,ok in groups:
     new=nm[p] if not relaxed.any() else lex(m[:,np.argsort(nm)])
     change=nm[z[idx]]!=new[j[idx]]
     iy=idx[change];ie=idx[change&ok]
     assert np.all(relaxed[j[iy]]|(p[j[iy]]!=z[iy]))
     R+=count(z,b,iy,K);E+=count(z,b,ie,K)
     if key=='release':screen[ie]+=1
    assert np.all(R<=T) and np.all(E<=R)
    hist[key].append(np.stack([T,R,E],axis=-1))
  print('histogram',seed,flush=True)
 for key,rows in hist.items():
  df=pd.DataFrame(np.indices((10,20,K,9)).reshape(4,-1).T,columns=['seed','field','cluster','level'])
  df.seed+=start;df.field+=1;df[['candidates','eligible','events']]=np.array(rows).reshape(-1,3)
  df.to_csv(out/f'{key}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
  if site=='H13' and key=='release':
   old=pd.read_csv(root/'hou_diag/records/cluster_table.csv.gz')
   assert np.array_equal(df.values,old.values)
 pd.DataFrame(stats,columns='seed field core train test candidates tie'.split()).to_csv(out/'design.csv',index=False)
 pd.DataFrame(naming,columns='seed split zone n_naming represented_classes represented_clusters n_scored correct'.split()).to_csv(out/'naming.csv',index=False)
 pd.DataFrame(audit,columns='seed field iterations polish loss dsm_weight labels_sha256'.split()).to_csv(out/'fits.csv',index=False)
 pd.DataFrame({'times':np.arange(201),'number_of_test_pixels':np.bincount(screen[vi],minlength=201)}).to_csv(out/'multiplicity.csv',index=False)
 print('PASS',site,'different locations',np.count_nonzero(screen),flush=True)
if __name__=='__main__':scenarios(sys.argv[1])
