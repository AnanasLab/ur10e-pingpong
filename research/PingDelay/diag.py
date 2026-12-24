import numpy as np,sys
from pathlib import Path
for p in sys.argv[1:]:
 d=np.load(p)
 a=d['a'];obs=d['obs'];print(p,d['accepted'],d['seen'],d['pred'].shape,'obs',obs.shape)
 if len(obs)==0:continue
 errors=[]
 for (t,x,y,z) in obs:
  actual=np.array([np.interp(t,a[:,0],a[:,j]) for j in (1,2,3)])
  errors.append(([x,y,z]-actual)*1000)
 print('bias',np.round(np.percentile(errors,[5,50,95],axis=0),2))
 print('start',np.round(obs[:7]*1000,1))
 print('pred',np.round(d['pred'][:3],3))
