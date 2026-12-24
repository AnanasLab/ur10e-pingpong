from pathlib import Path
import numpy as np
root=Path(__file__).parent
a,b=[np.load(root/('pace_'+s+'1798119996328599937.npz')) for s in ['original','fixed']]
for k in ['fc','steps','points']:
 print(k,a[k].shape,b[k].shape,np.array_equal(a[k],b[k]))
 assert np.array_equal(a[k],b[k])
for t in (a,b):
 e=t['events'];print('events',len(e),'p99,p999,max',np.percentile(e[:,2],[99,99.9,100]),'over 6/8',sum(e[:,2]>6),sum(e[:,2]>8),'last',e[-1].round(3))
 for d in [e[:2400],e[-2400:]]:
  print('vision',np.percentile(d[d[:,8]==1,3],[50,95,99,100]).round(3))
