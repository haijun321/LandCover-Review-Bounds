from support import *
def prepare(s,j):
 x,y,B,M=load(s);r=np.where(y>=0)[0]
 r=np.random.default_rng(90210+j).permutation(r)
 z=B[r];v=M[r]
 np.savez_compressed(rec/f'{s}_frame.npz',lo=z.min(1),hi=z.max(1),ml=v.min(1),mh=v.max(1),b=B[r,y[r]],m=M[r,y[r]])
def run(s,j,generate):
 if generate:prepare(s,j)
 with np.load(rec/f'{s}_frame.npz') as d:
  lo,hi,ml,mh,b,m=[d[k] for k in ['lo','hi','ml','mh','b','m']]
 n=len(lo);G=b.sum();N=m.sum();w=hi-lo;hb=.5*(lo+hi);hm=.5*(ml+mh)
 assert (b>=lo).all() and (b<=hi).all() and (m>=ml).all() and (m<=mh).all()
 d=100*G/N
 rng=np.random.default_rng(601000+j);data=[];trials=[]
 for k in [256,1024,4096]:
  U=rng.random((1000,k))
  for name,q in zip(['Uniform','Count','Width'],[np.ones(n)/n,law(mh),law(w)]):
   ind=np.searchsorted(np.cumsum(q),U)
   R=(w/q).max();eps=R*np.sqrt(np.log(40)/(2*k))
   e=(b-hb)/q;f=(m-hm)/q
   v=((b-hb)**2/q).sum()-(G-hb.sum())**2
   assert abs(hb.sum()+q@e-G)<1.e-6 and abs(hm.sum()+q@f-N)<1.e-6
   bh=hb.sum()+e[ind].mean(1);nh=hm.sum()+f[ind].mean(1)
   ratio=np.divide(100*bh,nh,out=np.full(len(bh),np.nan),where=nh>0)
   oracle=100*bh/N
   hits=np.abs(bh-G)<=eps
   unique=np.array([len(np.unique(i)) for i in ind])
   data.append([s,name,k,n,G,N,d,np.mean(oracle)-d,oracle.std(ddof=1),100*np.sqrt(v/k)/N,100*eps/N,hits.mean(),np.mean(bh>eps),np.mean(nh<=0),np.nanmean(ratio)-d,np.nanmean((ratio-d)**2)**.5,np.nanstd(ratio,ddof=1),np.nanmedian(abs(ratio-d)),unique.mean(),unique[0],bh[0],nh[0],ratio[0],np.max(q),R,100*np.sqrt((w*w/q).sum()/4/k)/N])
   trials.append(pd.DataFrame(dict(site=s,design=name,draws=k,rep=np.arange(1,1001),unique=unique,Ghat=bh,Nhat=nh,scaled=oracle,ratio=ratio,covered=hits,positive=bh>eps)))
 return pd.DataFrame(data,columns='site design draws frame G N gain bias empiricalSD exactSD halfWidth coverage certPositive invalid ratioBias ratioRMSE ratioSD ratioMedAE distinct firstDistinct firstG firstN firstRatio qmax R boundSD'.split()),pd.concat(trials)
if __name__=='__main__':
 out=Path(sys.argv[1]) if len(sys.argv)>1 else rec
 out.mkdir(exist_ok=True,parents=True)
 rows,raw=zip(*(run(s,j,'--prepare' in sys.argv) for j,s in enumerate(['H13J','H18','A7'],1)))
 df=pd.concat(rows);df.to_csv(out/'design.csv',index=False)
 pd.concat(raw).to_csv(out/'replicates.csv.gz',index=False,compression={'method':'gzip','mtime':0})
 print(df['site design draws bias empiricalSD exactSD coverage certPositive ratioRMSE halfWidth distinct'.split()].round(3).to_string(index=False))
