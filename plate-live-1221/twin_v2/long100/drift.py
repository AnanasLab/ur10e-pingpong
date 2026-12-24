from pathlib import Path
import numpy as np
for p in sorted(Path('.').glob('*.npz')):
 a=np.load(p);h=a['h']*100;xy=a['hits'][1:len(h)+1,1:3]*1000
 r=np.linalg.norm(xy,axis=1);b=abs(xy).max(axis=1)
 print(p.stem,len(h),'xy',np.round(np.mean(xy,axis=0),1),'std',np.round(np.std(xy,axis=0),1),'r1-10,11-50,51-100',np.round([np.median(x) if len(x) else -1 for x in (r[:10],r[10:50],r[50:])],1),'edge',round(75-b.max(),1),'<=15',int((b>=60).sum()),'h<25',int((h<25).sum()))
