from pathlib import Path
import numpy as np,csv
from fusion import *
root=Path("twin_v2/left_v8")
pairs={(r[0],round(float(r[1]),5)):np.array(r[2:4],float) for r in csv.reader(open(root/'pairs.csv'))}
def stats(files):
 B=[];GT=[];P=[]
 for f in files:
  a=np.load(f);b=a['b']
  gt=np.array([pairs.get((f.stem[5:],round(t,5)),[np.nan]*2) for t in b[:,2]])
  B.append(b);GT.append(gt);P.append(a['pred'])
 b=np.vstack(B);gt=np.vstack(GT);p=np.vstack(P)
 x,y,w,h,c=p.transpose(2,0,1)
 # nominal 40mm diameter, tolerance for range and blur
 keep=(w>12)&(w<30)&(h>12)&(h<35)&(x>60)&(x<255)&(y<235)&(abs(w-h)<10)
 cand=p[np.arange(len(b)),(c*keep).argmax(1)].copy()
 cand[~keep.any(1),4]=0
 vis=np.isfinite(gt[:,0]);print(len(files),len(b),'proxy',vis.sum())
 for name,q,th in [('log',b[:,9:14],.25),('top1',p[:,0],.25),('select',cand,.25),('low',cand,.08),('tiny',cand,.02)]:
  e=np.linalg.norm(q[:,:2]-.5-gt,axis=1)
  m=(q[:,4]>=th)&vis
  print(name,'raw',sum(m),'ok12',sum(m&(e<12)),'ok22',sum(m&(e<22)),'bad>35',sum(m&(e>35)),'total',sum(q[:,4]>=th))
 print('histogram biggest false objects',end=' ')
 from collections import Counter
 print(Counter(map(tuple,np.rint(b[vis&(b[:,13]>=.25)&(np.linalg.norm(b[:,9:11]-gt,axis=1)>35),9:11]/5).astype(int)*5)).most_common(5))
files=sorted(root.glob('cand-real-*.npz'))
stats(files[:25])
if len(files)>25:stats(files[25:])
