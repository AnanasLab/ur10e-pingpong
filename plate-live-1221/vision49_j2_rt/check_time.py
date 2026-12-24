from pathlib import Path
import numpy as np
d=Path(__file__).parent
for m in ['old','new']:
 files=sorted(d.glob('pace_'+m+'*.npz'))
 a=np.vstack([np.load(f)['events'] for f in files])
 print(m,len(a),'p99,p999,max',np.percentile(a[:,2],[99,99.9,100]),'over6/8',sum(a[:,2]>6),sum(a[:,2]>8))
 print('max noncpu',np.max(a[:,6]-a[:,7]),'cpu',np.max(a[:,7]))
 for f in files:
  data=np.load(f); e=data['events']
  print(f.name,'last',e[-1].round(3),'worst',e[e[:,2].argmax()].round(3))
  if m=='new':
   b=np.load(str(f).replace('pace_new','pace_old'))
   print('same',np.array_equal(b['fc'],data['fc']),np.array_equal(b['steps'][:,15:],data['steps'][:,15:]))
