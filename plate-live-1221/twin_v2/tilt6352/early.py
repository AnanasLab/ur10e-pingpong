from pathlib import Path
import numpy as np
from collections import defaultdict
s=defaultdict(list)
for p in sorted(Path('.').glob('*.npz')):
 d=int(p.stem.split('_')[1])/100
 if d<0:continue
 a=np.load(p)
 xyz=a['hits'][:3,1:4]*1000
 s[d].append([*xyz[:,0],*([float('nan')]*(3-len(xyz))),a['hits'][0,4],a['hits'][0,5]])
for d in sorted(s):
 a=np.array(s[d]);print(d,len(a),np.nanmedian(a,axis=0).round(3),np.nanpercentile(a[:,2],[10,90]).round(1))
