from support import *
def limits(num,den,B,M,sets=None,outside=False):
 assert den>0 and np.all(np.abs(B)<=M+1e-9)
 results=[]
 for side in [-1,1]:
  t=0.;rr=np.arange(len(B))
  def win(t):
   H=side*(B-t*M)
   if sets is not None:
    for i,c in sets.items():H[i,~c]=-np.inf
   sel=H.argmax(1)
   return sel,H[rr,sel]
  for it in range(1,101):
   c,v=win(t);ix=(v>0) if outside else slice(None)
   b=B[rr,c][ix].sum();m=M[rr,c][ix].sum()
   nt=(num+b)/(den+m)
   if abs(t-nt)<1e-13:break
   t=nt
  else:raise ArithmeticError()
  v=win(nt)[1]
  res=num-nt*den+side*(np.maximum(v,0) if outside else v).sum()
  assert abs(res)<1e-6
  results.append([100*nt,float(b),int(m),it,float(res)])
 return np.array(results)
def relax(num,den,b,m):
 z=[]
 for side in [-1,1]:
  t=0.
  for it in range(100):
   i=side*(b-t*m)>0
   v=(num+b[i].sum())/(den+m[i].sum())
   if abs(t-v)<1e-13:break
   t=v
  assert it<99
  z.append(v)
 return np.array(z)
def study(s):
 g=['H13','H13R'] if s=='H13J' else [s]
 x,y,B,M=load(s);r=np.where(y>=0)[0]
 num=B[r,y[r]].sum();den=M[r,y[r]].sum()
 u=y<0;B=B[u];M=M[u]
 L=limits(num,den,B,M)
 L0=limits(num,den,B,M,outside=True)
 ev=pd.concat([pd.read_csv(rec/f'{v}_events.csv') for v in g])
 e1=relax(num,den,ev.contrast.values*ev.n.values,ev.n.values)
 b=[];m=[]
 for v in g:
  for p in sorted((cache/v).glob('s*.npz')):
   d=np.load(p);b.append(d['b'][u]);m.append(d['m'][u])
 b=np.stack(b,axis=1);m=np.stack(m,axis=1)
 assert np.allclose(b.sum(1),B.sum(1)) and np.array_equal(m.sum(1),M.sum(1))
 nz=m>0;e2=relax(num,den,b[nz],m[nz]);conf=[]
 for j,side in enumerate([-1,1]):
  t=e2[j]
  loss=np.maximum(side*(b-t*m),0).sum(1)-(side*(B-t*M)).max(1)
  assert loss.min()>-1e-8
  conf.extend([(loss>1e-8).sum(),loss.sum()])
  assert abs(side*(num-t*den)+(side*(B-t*M)).max(1).sum()+loss.sum())<1e-5
 assert e1[0]<=e2[0]+1e-9<=L[0,0]/100+2e-9 and e1[1]>=e2[1]-1e-9>=L[1,0]/100-2e-9
 w=np.ptp(B,axis=1);q=law(w);W=w.sum();a=num+B.min(1).sum();h=num+B.max(1).sum()
 cw=np.cumsum(np.sort(w)[::-1])
 k=lambda d:0 if d<0 else (np.inf if len(cw)==0 or d>=cw[-1] else int(np.searchsorted(cw,d,side='right'))+1)
 data=[s,len(r),len(B),int((M.sum(1)>0).sum()),den,num,100*num/den,*(e1*100),*(e2*100),*L.ravel(),*L0[:,0],*conf,a,h,W,(w>0).sum(),k(-a),k(h),np.searchsorted(cw,W*.5)+1,(w/q).max(),100*(1-np.ptp(L[:,0])/(100*np.ptp(e1))),100*(1-np.ptp(L[:,0])/(100*np.ptp(e2)))]
 print(s,'pp',np.round([100*num/den,*e1*100,*e2*100,*L[:,0],*L0[:,0]],4),'k',data[-6:],flush=True)
 return data
if __name__=='__main__':
 cols='site test unknown varied N G delta evLo evHi stLo stHi lo loB loM loIt loRes hi hiB hiM hiIt hiRes valLo valHi confLo lossLo confHi lossHi marginLo marginHi W posWidth minPlus minMinus halfWidth R reduction_ev reduction_st'.split()
 t=[]
 for s in ['H13J','H18','A7','H13','H13R']:
  t.append(study(s));pd.DataFrame(t,columns=cols).to_csv(rec/'bounds.csv',index=False)
