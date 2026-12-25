from common import *
W=weights()['paired']
def analyze(site):
 nr,nc,K=site_info(site);out=root/site/'results';df=pd.read_csv(out/'design.csv');assert len(df)==200
 start=111 if site=='H13R' else 101
 eout=[];sout=[];histories=[]
 for split in ['release','spatial','buffertrain','pooled']:
  d=pd.read_csv(out/f'{split}.csv.gz')
  freq=np.indices((10,20,K,9)).reshape(4,-1).T+[start,1,0,0]
  assert np.array_equal(d.values[:,:4],freq)
  t,r,e=[d[x].values.reshape(200,K,9) for x in ['candidates','eligible','events']]
  assert np.array_equal(df.candidates,total(t))
  E=total(e);eligible=total(r)
  for area in ([1,5,10,20] if split=='release' else [10]):
   cap=int(df.core[0]*area/100+.5);alpha=np.minimum(1,cap/np.maximum(1,df.candidates.to_numpy()))
   a=scheme(t,r,e,alpha);U=a['uniform'];D=E.sum()
   s=pd.DataFrame(dict(seed=df.seed,field=df.field,split=split,area=area,cap=cap,d=df.candidates,eligible=eligible,events=E,**a))
   histories.append(s)
   if split=='release' and area==10:
    z=pd.read_csv(out/'multiplicity.csv');assert z.number_of_test_pixels.sum()==df.test[0] and z.times@z.number_of_test_pixels==D
    if site=='H13':
     b=pd.read_csv(root/'hou_diag/records/regimes.csv').query("area==10 and scoring=='test' and naming=='train'")
     for a1,b1 in [('uniform','uniform'),('events','events'),('global_matched','matched'),('strat_matched','cluster_matched'),('strat_area','cluster_uniformpriority'),('global_area','priority')]:
      assert np.allclose(s[a1],b[b1])
    print(site,'core/train/test, unique ev, over, ties:',df.core[0],df.train[0],df.test[0],z.number_of_test_pixels[1:].sum(),(alpha<1).sum(),df.tie.sum())
   def row(label,delta,before,after,subset='all',mask=np.ones(200)):
    den=W@(E*mask);good=den>0
    if not np.any(good):return
    x=100*(W[good]@(delta*mask))/den[good];point=100*(delta@mask)/(E@mask)
    eout.append([site,split,area,subset,label,mask.sum(),int(E@mask),100*(before@mask)/(E@mask),100*(after@mask)/(E@mask),point,*np.quantile(x,[.025,.975]),good.sum()])
   for name,v in a.items():
    prop=name.endswith(('between','within','exposure','residual'))
    if prop:row(name,v,np.zeros_like(E),v)
    elif name!='uniform':row(name,v-U,U,v)
    if split=='release' and area==10 and name in ('global_matched','strat_matched','global_area','strat_area'):
     for tag,mm in [('over',alpha<1),('grid1',(df.field<=10).values),('grid2',(df.field>10).values)]:
      row(name,v-U,U,v,tag,mm.astype(float))
     for seed in range(start,start+10):
      cond=df.seed.values==seed
      sout.append([site,seed,name,int(E[cond].sum()),100*E[cond].sum()/D,100*(v-U)[cond].sum()/E[cond].sum() if E[cond].sum()>0 else np.nan,100*(v-U)[~cond].sum()/E[~cond].sum()])
   for c in ['matched','area','area_half','matched_half']:
    x=a['strat_'+c];y=a['global_'+c];row('strat_minus_global_'+c,x-y,y,x)
 x=pd.DataFrame(eout,columns='site split pct subset contrast trials events before after delta low high draws'.split())
 x.to_csv(out/'estimates.csv',index=False)
 pd.DataFrame(sout,columns='site seed contrast events event_share delta omit_delta'.split()).to_csv(out/'by_seed.csv',index=False)
 pd.concat(histories).to_csv(out/'trials.csv',index=False)
 focus=x.query("pct==10 and subset=='all' and (contrast in ['global_matched','strat_matched'] or (split=='release'))")
 print(focus[['split','contrast','events','before','after','delta','low','high']].round(3).to_string(index=False))
if __name__=='__main__':
 for s in sys.argv[1:]: analyze(s)
