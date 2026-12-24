import sys
sys.path.insert(0,'vision49_live')
exec(open('analysis/contact_fit.py').read().split('rows=[]')[0])
lags=np.array(json.load(open('vision49_live/plate_lag_v2.json'))['lag_seconds'])
ds=[d for d in sorted(Path('logs').glob('real-179796*')) if d.name[11:15]>='6039' and (d/'rally.npz').exists()]
import sys
sys.path.insert(0,'vision49_live')
from engine import SideDetections
import contextlib,io

import engine
from types import SimpleNamespace
from collections import deque
class Feed:
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   a=rows[self.i];self.i+=1
   yield a[0],a[1:4],a[4:].reshape(3,5)
class Audit(engine.Ballistic):
 def push(self,rays_,hit):
  for ts,j,o,u in rays_:
   raw.append([tm,ts+self.delta[j],j,*o,*u])
  plan=super().push(rays_,hit)
  if plan is not None and rays_:
   use=[u for u in self.buf if u[0]+self.delta[u[1]]>self.start+.009]
   if use: rec.append([tm,self.start,plan[2],plan[3],*plan[4],*plan[1],len(raw),len(use),self.flight])
  return plan
for d in Path("logs").glob("real-1797885655*"):
 if not all((d/k).exists() for k in ('rally.npz','detections.bin','mount.npz','epoch.txt')):continue
 if not len(np.load(d/'rally.npz').get('forecasts',[])):continue
 exec(open('analysis/contact_fit.py').read().split('rows=[]')[0].replace("b=a['feedback']","b=s[:,[0,3,4,5,6,7,8,9,10,11,12,13,14]]"));lags=np.array(engine.CAL['lag_seconds']);read(d);get()
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=epoch;rows=rows[rows[:,0]>=0]
 r=engine.Rally.__new__(engine.Rally)
 r.source=Feed();r.source.i=0;r.epoch=0.;r.side=engine.SideDetections();r.history=deque(maxlen=80);r.points=[];r.first=None
 r.track=engine.Tracker();r.player=SimpleNamespace()
 r.filter=Audit(engine.BASE_LAG-np.array(engine.CAL['relative_lag_s']),O)
 rec=[];raw=[];nxt=0
 for i,tm in enumerate(t):
  if tm<0:continue
  x=np.r_[s[i,3:9],jaw];r.history.append((tm,x))
  if tm<nxt-1e-6:continue
  nxt=max(nxt+1/60,tm+.001)
  r.vision(x,tm)
 raw=np.array(raw);rec=np.array(rec)
 obs=[(q[1],int(q[2]),q[3:6],q[6:]) for q in raw]
 out=[]
 for ti in hits:
  v=impact(ti)
  if not v:continue
  at=v[0];x,R=pose(qt(at));ball=x+R@np.r_[v[6:8],.02+v[5]]
  out.append([at,*(ball-O),v[8],v[9],v[10],*v[6:8]])
 print(d.name,len(out),len(hits),len(rec),flush=True)
 np.savez('offline/x7/data/'+d.name+'.npz',raw=raw,rec=rec,out=np.array(out),O=O)
