import numpy as np
for k in ('free_best','step000500','step001000','final'):
 a=np.load(k+'-data.npz');x=a['x'];w=a['w'];n=x[:,1]
 if k=='free_best':
  assert np.array_equal(n,np.load('ref.npy')[:,1])
  b=x
 i=(n==100)&(b[:,1]==100)
 print(k, n.mean(),sum(n>=10),sum(n==100),sum((n==100)&(x[:,23]==0)),np.percentile(w[:,86],95),np.percentile(x[:,34:36],95,axis=0),np.median(x[i,29]/b[i,29]-1)*100)
