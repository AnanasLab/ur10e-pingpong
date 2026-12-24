exec(open("analysis/contact_fit.py").read().split("rows=[]")[0])
from engine import Rally
from contextlib import closing
from forecast49 import Ballistic
import numpy as np
from collections import defaultdict
lags=np.array(json.load(open('plate_lag_v2.json'))['lag_seconds'])
stats=defaultdict(list)
class Source:
 shift=SHIFT
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   r=rows[self.i];self.i+=1
   yield r[0],r[1:4],r[4:].reshape(3,5)
for d in sorted(Path('logs').glob('real-17979473*')):
 read(d);get()
 hits=np.array([p[np.argmin(abs(p[:,0]-(fc[fc[:,1]==i][0,0]-.10))),0] for i in np.unique(fc[:,1])])
 obs=rays()
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=epoch
 src=Source()
 with closing(Rally(src,a['neutral'],(off,B))) as r:
  r.weights=dict(np.load('offline/current.npz'))
  assert isinstance(r.filter,Ballistic)
  r.epoch=r.armed=r.lastpacket=0.
  src.i=0
  next_t=0.
  plans=[]
  for k,tm in enumerate(t):
   if tm<0:continue
   x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
   if tm<next_t-.000001:continue
   next_t+=1/60;r.vision(x,tm)
   if r.filter.plan is not None:
    pos,v,stamp,cross,dest,incoming=r.filter.plan
    plans.append([tm,r.filter.flight,stamp,cross,*dest,*v,incoming])
  plans=np.asarray(plans)
  for i,ti in enumerate(hits[1:],1):
   v=impact(ti);at=v[0];x,R=pose(qt(at));pt=x+R@np.r_[v[6:8],.02]
   for lead in [.15,.1,.2]:
    for label,arr in [('original',fc),('replay',plans)]:
     a1=arr[(arr[:,1]==i)&(arr[:,0]<=at-lead)]
     if not len(a1):continue
     pr=a1[-1]
     stats[lead,label].append((pr[4:6]+pr[6:8]*(at-pr[3])+O[:2]-pt[:2])*1000)
for k,z in stats.items():
 a=np.array(z);print(k,len(z),np.percentile(np.linalg.norm(a,axis=1),[50,90]).round(1),a.mean(0).round(1),a[:,0].round().astype(int) if k[0]==.15 else '')
