from pathlib import Path
import numpy as np
for f in sorted(Path(__file__).parent.glob('pace_*.npz')):
 d=np.load(f)['events']
 print(f.name,'count',len(d),'miss',sum(d[:,2]>=8))
 for i in [0,1,2]:
  a=d[(d[:,8]==i)&(d[:,4]>.15)]
  if len(a):print(i,len(a),np.round(np.percentile(a[:,2:8],[50,99,100],axis=0),2))
 print('worst',d[d[:,2].argsort()[-4:]].round(3))
