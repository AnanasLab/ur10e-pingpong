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
 a=a[(a[:,0]>i0-.6)&(a[:,0]<=t[-1])]
 tr=Tracker();e=Estimator(q(i0));stream=[]
 for row in a:
  ts=row[1:4];b=row[4:].reshape(3,5)
  CAMS[0]['T']=cameras(ctrl.poses(np.r_[s[np.searchsorted(t,ts[0],side='right')-1,3:9],jaw]))['wrist']
  hit=tr.push(ts,b[:,4]<=0,b)
  if hit is not None:
   ti,y,down=hit
   e.update(dict(updates=[dict(ball=(ti,y-SHIFT,down))]))
  rays=[]
  for j,box in enumerate(b):
   uv=view(j,box)
   if uv is not None:
    o,u=ray(j,uv)
    rays.append((ts[j],j,o,u))
  stream.append((row[0],rays,e.flight,e.plan,hit,ts,b,CAMS[0]["T"]))
 return stream
for f in files:
 if not read(f) or tag!='3265':continue
 for tm,rr,flight,old,hit,*_ in load_data():
  if hit and 12.05<hit[0]<12.38:print(round(hit[0],3),round(hit[1][2],3),[r[1] for r in rr])
