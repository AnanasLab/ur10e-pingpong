import numpy as np,glob,cv2
from pathlib import Path
from plate import attach,ctrl,Q,WIDTH,FACE,SHIFT
from scipy.signal import find_peaks
from scipy.interpolate import CubicSpline
from projection import project
jaw=ctrl.target(Q,WIDTH)[6]
def pose(q):
 T=ctrl.poses(np.r_[q,jaw])['tool0']
 return T[:3,3]+T[:3,:3]@off,T[:3,:3]@B
def read(f):
 global s,p,off,B,t,arm,q,ref,raw,d,tag,i0,mins
 d=f.parent;tag=d.name[11:15]
 a=np.load(f);s=a['steps'];p=a['points']
 if not len(p):return False
 off,B=attach(**dict(np.load(d/'mount.npz')))
 ok=(abs(s[:,15:21]-a['neutral']).max(1)<1e-10)
 arm=s[np.where(ok[:-2]&ok[1:-1]&(s[2:,0]>=1.2)&(abs(s[2:,3:9]-a['neutral']).max(1)<.002))[0][0]+2,0]
 t=s[:,0]-arm;q=CubicSpline(t,s[:,3:9]);ref=CubicSpline(t,s[:,15:21]);raw=CubicSpline(t,s[:,21:27])
 i0=t[np.where(s[:,1]>0)[0][0]]
 p=p[p[:,0]>i0-.42]
 mins=find_peaks(-p[:,3],prominence=.065,distance=7)[0]
 return True
files=sorted(Path('logs').glob('real-*/rally.npz'))
from fusion import Tracker,CAMS,view,ray,OFF
from sorbonne.model import cameras
from flight import Estimator
from collections import Counter
O=FACE+SHIFT
lags=np.array([.070,.0673,.0805])
def load_data():
 a=np.fromfile(d/'detections.bin').reshape(-1,19)
 a[:,1:4]-=lags
 valid=np.array([[view(j,b) is not None for j,b in enumerate(r[4:].reshape(3,5))] for r in a])
 tm=np.sum(a[:,1:4]*valid,axis=1)/np.maximum(valid.sum(1),1)
 diff=(tm[valid.sum(1)>=2,None]-p[:,0]).ravel()
 ep=Counter(np.round(diff,7)).most_common(1)[0][0]
 a[:,:4]-=ep
 return a
from engine import Rally
from contextlib import closing
from playback import Replay
import time
timings=[]
for f in files:
 if not read(f):continue
 rows=load_data()
 src=Replay(rows);src.shift=SHIFT
 src.i=0;src.epoch=0.
 neutral=np.load(f)['neutral']
 with closing(Rally(src,neutral,(off,B))) as r:
  r.epoch=r.armed=r.lastpacket=0.
  x0=np.r_[neutral,jaw]
  r.controller.reset(x0)
  next_t=0.
  for k,tm in enumerate(t):
   if tm<0:continue
   x=np.r_[s[k,3:9],jaw]
   r.history.append((tm,x))
   if tm<next_t-.000001:continue
   next_t=max(next_t+1/60,tm+.001)
   r.t=tm
   r.controller.x[:6]=s[k-1,15:21]
   r.controller.v[:6]=(s[k-1,15:21]-s[k-2,15:21])/.008
   before=time.perf_counter()
   r.decide(x,s[k,9:15])
   if r.calls:timings.append(1000*(time.perf_counter()-before))
   if r.reason:break
   if r.player.plan is not None:
    assert r.player.plan is r.filter.plan and np.isfinite(r.goal).all()
  print(tag,r.calls,r.player.flight,r.reason,round(r.forecasts[0][0]-p[mins[0],0],3) if r.calls else None)
  assert r.calls and r.forecasts[0][0]>p[mins[0],0]
print('ms',np.percentile(timings,[50,95,99,100]))

