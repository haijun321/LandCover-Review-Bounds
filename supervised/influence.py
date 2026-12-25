"""Exploratory omission of the largest FMVDC candidate set, no refitting."""
from pathlib import Path
import sys,pandas as pd
p=Path(sys.argv[1]);x=pd.read_csv(p/'results'/'trials.csv').query("split=='release' and area==10")
d=pd.read_csv(p/'results'/'design.csv')
x=x.merge(d[['seed','field','candidates']],on=['seed','field'],validate='1:1')
assert len(x)==200
i=x.candidates.idxmax();print(x.loc[i,['seed','field','candidates','events','global_matched','uniform']].to_string())
for a in [x,x.drop(i)]:
 print('pairs, area and matched',len(a),*[100*(a['global_'+k]-a.uniform).sum()/a.events.sum() for k in ('area','matched')])
