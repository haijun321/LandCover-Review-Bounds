"""Offline arithmetic checks and publication summaries from original, aggregate data."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
root=Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent
out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
base={'H13':[15,400,12080,63437,306070,13.31218635410865,-29.12395986437382,40.48974065697032,171633,34.006208609271525],
      'H18':[20,200,213759,60826,321138,6.41040331484466,-27.500634838858478,22.510025620433947,47407,19.711263619309598],
      'AUG':[7,200,73757,15360,447672,2.064830767248636,-15.03999828535862,16.22273017798774,10269,28.155564895535335]}
acc=[]; comparisons=[];allcost=[];recalls=[];roots=[]
for s,(K,R,V,cap,N,G,L,H,k,oa0) in base.items():
 d=root/f'data_{s}'
 t=pd.read_csv(d/f'{s}_trials.csv')
 r=pd.read_csv(d/f'{s}_roots.csv').set_index('policy')
 cost=pd.read_csv(d/f'{s}_cost.csv')
 allcost.append(cost)
 assert len(t)==R and t.seed.nunique()*20==R and len(t.drop_duplicates(subset=['seed','field']))==R
 assert np.array_equal(np.minimum(t.candidates,cap),t.slots)
 assert (t.C_V>=t.changed_V).all() and (t.changed_V>=t.events_V).all()
 assert t.events_V.sum()==N and (t.slots>=0).all()
 p=r.loc['priority']
 assert np.allclose([p.coverage_pp,p.low_pp,p.high_pp,p.kplus],[G,L,H,k],rtol=0,atol=1.e-8)
 for key,row in r.iterrows():
  assert row.slots==t.slots.sum() and row.site==s
  if key=='priority_7groups':
   n=t.events_coarse.sum();num=(t.hits_coarse_priority-t.hits_coarse_uniform).sum()
  else:n=N;num=(t['hits_'+key.replace('_plus_null','')]-t.hits_uniform).sum()
  assert row.N==n and abs(num-row.G)<1.e-6 and abs(row.coverage_pp-100*num/n)<1.e-8
  for side in ['low','high']:
   assert abs(100*(num+row[side+'_B'])/(n+row[side+'_M'])-row[side+'_pp'])<1.e-8
   assert abs(row[side+'_resid'])<1.e-6
  assert abs(100*row.Flo/row.slots-row.slot_yield_lo_pp)<1.e-8
  assert abs(100*row.Fhi/row.slots-row.slot_yield_hi_pp)<1.e-8
  assert row.margin_previous<=0<row.margin_k and row.low_pp<0<row.high_pp
  roots.append([s,key,row.coverage_pp,row.low_pp,row.high_pp,row.kplus,row.slot_yield_lo_pp,row.slot_yield_hi_pp])
 with np.load(d/f'{s}_confusion.npz',allow_pickle=False) as data:conf=data['confusion']
 assert conf.shape==(R//20,21,K,K) and np.all(conf.sum((2,3))==V)
 sz=conf[0,0].sum(1)
 assert (sz==conf.sum(3)).all() and (sz>0).all()
 major=np.argsort(-sz,kind='stable')[:3]
 for grp,m in [('old',conf[:,0,:,:]),('new',conf[:,1:,:,:].reshape(-1,K,K))]:
  oa=np.trace(m,axis1=1,axis2=2).astype(float)/V
  pe=(m.sum(2)*m.sum(1)).sum(1)/V**2
  kappa=(oa-pe)/(1.-pe)
  mean_rec=100*np.diagonal(m,axis1=1,axis2=2).mean(0)/sz
  if grp=='old':assert abs(100*oa.mean()-oa0)<1.e-8
  acc.append([s,grp,len(m),100*oa.mean(),100*oa.std(ddof=1),kappa.mean(),kappa.std(ddof=1),mean_rec.mean(),*list(major+1),*list(mean_rec[major])])
  for j in range(K):recalls.append([s,grp,j+1,sz[j],mean_rec[j]])
 for method in ['uniform','priority','disagree']:
  hit=t['hits_'+method];slots=t['inspections_V_'+method]
  assert (hit>=-1.e-10).all() and (hit<=slots+1.e-7).all() and (slots<=t.C_V+1.e-7).all() and (slots<=t.slots+1.e-7).all()
  comparisons.append([s,method,hit.sum(),slots.sum(),100*hit.sum()/N,100*hit.sum()/slots.sum(),100*(hit.sum()/slots.sum()-t.hits_uniform.sum()/t.inspections_V_uniform.sum()),int(t.C_V.sum()-t.changed_V.sum())])
def report(name,cols,rows):
 t=pd.DataFrame(rows,columns=cols.split())
 t.to_csv(out/(name+'.csv'),index=False)
 if name!='recalls':print(t.round(5).to_string(index=False))
report('accuracy','scene group n OA_pct OA_sd_pct kappa kappa_sd AA_pct id1 id2 id3 recall1_pct recall2_pct recall3_pct',acc)
report('recalls','scene group class_id V_size recall_pct',recalls)
report('yields','scene method expected_hits_V expected_reviewed_V coverage_V_pct yield_V_pct yield_V_gap_pp possible_unchanged_V',comparisons)
report('bounds','scene method gain_pp lo_pp hi_pp kplus slot_lower_pp slot_upper_pp',roots)
costs=pd.concat(allcost);costs.to_csv(out/'cost.csv',index=False);print(costs.round(3).to_string(index=False))
print('PASS. Original 800-trial coverage, bounds, thresholds and accuracy match the archived release. Summary and endpoint arithmetic checked. Verifying extrema and assignment optimality requires the source partitions.')
