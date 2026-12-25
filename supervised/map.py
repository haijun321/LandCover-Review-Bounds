"""python map.py PRED SCORE H18_trials.csv NEW_PDF. No labels read."""
from pathlib import Path
import sys
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
path,obs,oldtab,out=map(Path,sys.argv[1:])
if out.exists():raise SystemExit("choose a fresh target")
def get(s,f):return np.load(path/f'p{s}_{f:02d}.npz')['pred'][8:392,2:1586]
changes=np.zeros((384,1584),np.uint16)
tr=pd.read_csv(obs/'trials.csv').query('cap_pct==10').set_index(['seed','field'])
for s in range(101,111):
 old=get(s,0)
 for f in range(1,21):
  dif=old!=get(s,f)
  assert dif.sum()==tr.loc[(s,f)].candidates
  changes+=dif
co=['#6d9f47','#a5cf7b','#386948','#1a4233','#8fba99','#9c8161','#4294cc','#e8aa74','#aa5250','#ded5bc','#b4aca0','#967c93','#485062','#b99bb7','#dc8eaa','#53477a','#eece72','#8bc8c7','#c6d9dc','#995931']
cr=['#edf1f4','#aacecc','#57aaa9','#198d88','#0b5965','#e7ae4e','#b64728']
navy='#153447';orange='#b64728';teal='#017a70'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'axes.edgecolor':navy,'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy})
fig=plt.figure(figsize=(5.36,6.19))
for ix,(top,a,cs,title,label) in enumerate([(0.953,get(101,0)-1,co,'Initial supervised map for seed 101',list(map(str,range(1,21)))),(.613,np.digitize(changes,[1,3,6,11,21,51]),cr,'Number of supervised refits changing each prediction',['0','1–2','3–5','6–10','11–20','21–50','51–200'])]):
 fig.text(.008,top+.016,'('+['a','b'][ix]+')  '+title,weight='bold',size=9.1)
 ax=fig.add_axes([.009,top-.207,.982,.207]);ax.axis('off')
 ax.imshow(a,cmap=colors.ListedColormap(cs),interpolation='none',vmin=-.5,vmax=len(cs)-.5)
 bx=fig.add_axes([.009,top-.266,.982,.047]);bx.axis('off')
 for j,c in enumerate(cs):
  bx.add_patch(Rectangle((j/len(cs),.59),.989/len(cs),.41,fc=c,ec='none'))
  bx.text((j+.5)/len(cs),.43,label[j],ha='center',va='top',size=7.9)
fig.text(.008,.291,'(c)  Candidate counts for the same 200 pairs',weight='bold',size=9.1)
ax=fig.add_axes([.108,.077,.858,.176])
a=pd.read_csv(oldtab).set_index(['seed','field']).loc[tr.index].candidates.values
b=tr.candidates.values
idx=a.argsort()
for y,name,col,style in [(a,'FMVDC',navy,'o'),(b,'Extra Trees',teal,'s')]:
 ax.scatter(np.arange(1,201),100*y[idx]/608256,label=name,s=6,color=col,marker=style,edgecolors='none')
ax.axhline(10,ls='--',lw=1.05,color=orange,label='10% cap',zorder=1)
ax.set_xlim(-1,203);ax.set_xticks([1,50,100,150,200]);ax.set_xlabel('Pair rank by FMVDC candidate count',labelpad=3)
ax.set_ylabel('% of core',labelpad=3);ax.spines[['top','right']].set_visible(False);ax.set_ylim(-1,max(100*a.max()/608256,100*b.max()/608256)*1.07)
ax.legend(frameon=False,ncol=3,loc='upper left',columnspacing=.85,handletextpad=.35,handlelength=1.4,markerscale=1.75,fontsize=7.8,borderpad=.12)
print('min/max candidates',a.min(),a.max(),b.min(),b.max(),'sites changing',np.count_nonzero(changes),'max',changes.max())
fig.savefig(out,dpi=400)
