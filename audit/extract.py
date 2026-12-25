from common import *
base=Path(os.environ.get('DENSE_DIR',root.parent.parent/'dense'))
cache=root/'cache';cache.mkdir(exist_ok=True)
rec=root/'records';rec.mkdir(exist_ok=True)
def inputs(site):
 if site in ('H13','H13R'):
  f=Path(os.environ.get('HOU_RAW',base.parent/'newstudy/houdata/dfc2013.mat'))
  assert hashlib.sha256(f.read_bytes()).hexdigest()=='afca17b81c00655f967b07d4b85d65ac8f0a37c60afcd1e24d508b85a856a178'
  t=io.loadmat(f,variable_names=['train','test'])
 else:t={k:np.load(base/site/'cache'/f'{k}.npy') for k in ('train','test')}
 return [t[k].astype(int).ravel(order='F')-1 for k in ('train','test')]
def extract(site):
 nr,nc,K=site_info(site);wd=base/site;fits=wd/'fits'
 if site=='H13':fits=Path(os.environ.get('HOU_FITS',base.parent/'newstudy/hou/fits'))
 tr,te=inputs(site);ix=core(nr,nc)[0];ti=ix[tr[ix]>=0];x=ix[tr[ix]<0]
 assert (te[ti]<0).all()
 out=cache/site;out.mkdir(exist_ok=True)
 np.save(out/'x',x);np.save(out/'y',te[x])
 tab=pd.read_csv(wd/'results/release.csv.gz')
 T=tab.candidates.values.reshape(200,K,9);alpha=np.minimum(1.,int(.1*len(ix)+.5)/np.maximum(1,total(T)))
 ag=alloc(T,alpha)[:,0,:];tgt=pd.read_csv(wd/'results/trials.csv').query("area==10 and split=='release'").reset_index(drop=True)
 F=pd.read_csv(wd/'results/fits.csv')
 start=111 if site=='H13R' else 101;h=[];checks=[]
 for s in range(start,start+10):
  def labels(f):
   y=np.load(fits/f'f{s}_{f:02d}.npz')['y']
   assert hashlib.sha256(y.tobytes()).hexdigest()==F.loc[(F.seed==s)&(F.field==f),'labels_sha256'].item()
   return y.astype(int)
  z=labels(0);sc=sum((z[x]==z[x+a]).astype(int) for a in [-1,1,nr,-nr,nr-1,nr+1,1-nr,-1-nr])
  names=lex(np.bincount(z[ti]*K+tr[ti],minlength=K*K).reshape(K,K));old=names[z]
  M=np.zeros(len(x),dtype=np.uint16);B=np.zeros(len(x));vis=te[x]>=0;ok=old[x]==te[x]
  for f in range(1,21):
   q=(s-start)*20+f-1;j=labels(f)
   name=lex(np.bincount(j*K+old,minlength=K*K).reshape(K,K))
   ch=old[x]!=name[j[x]];r=np.flatnonzero(ch);ep=ch&ok
   M[r]+=1;B[r]+=ag[q,sc[r]]-alpha[q]
   hist=np.bincount(sc[ch&~vis],minlength=9)
   for k,v in enumerate(hist):
    if v:h.append([s,f,k,ag[q,k]-alpha[q],v])
   e=int(ep.sum());g=ag[q]@np.bincount(sc[ep],minlength=9)-alpha[q]*e
   assert e==tgt.events[q] and abs(tgt.global_area[q]-tgt.uniform[q]-g)<1e-6
   checks.append([s,f,e,g,int(hist.sum())])
  np.savez(out/f's{s}.npz',old=old[x].astype('uint8'),b=B,m=M)
  print(site,s,flush=True)
 pd.DataFrame(h,columns='seed field level contrast n'.split()).to_csv(rec/f'{site}_events.csv',index=False)
 pd.DataFrame(checks,columns='seed field N G changes'.split()).to_csv(rec/f'{site}_check.csv',index=False)
if __name__=='__main__':
 for s in sys.argv[1:]:extract(s)
