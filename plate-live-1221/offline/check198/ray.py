import numpy as np,sys
from pathlib import Path
from plate import attach,ctrl,Q,WIDTH,FACE,SHIFT
from scipy.signal import find_peaks
from scipy.interpolate import interp1d
from scipy.optimize import brentq
d=Path(sys.argv[1]);z=np.load(d/'rally.npz')
s=z['steps'];fc=z['forecasts'];p=z['points'];b=z['feedback']
offset=s[np.flatnonzero(s[:,1]>0)[0],0]-fc[0,0]
off,B=attach(**dict(np.load(d/'mount.npz')))
q=interp1d(b[:,0]-b[0,0]-offset,b[:,1:7],axis=0)
def pose(t):
 T=ctrl.poses(np.r_[q(t),ctrl.target(Q,WIDTH)[6]])['tool0']
 return T[:3,3]+T[:3,:3]@off,T[:3,:3]@B
hits=p[find_peaks(-p[:,3],prominence=.06,distance=10)[0],0]
print('origin',FACE+SHIFT,'hits',len(hits),offset)
def fit(t,sgn):
 dt=p[:,0]-t
 ix=(dt*sgn>.024)&(dt*sgn<.155)
 return np.polyfit(dt[ix],p[ix,1:4]+np.outer(dt[ix]**2,[0,0,4.905]),1)
from fusion import ray,OFF
from projection import CAMS,project
from sorbonne.model import cameras
det=np.fromfile(d/'detections.bin').reshape(-1,19);det[:,:4]-=float((d/'epoch.txt').read_text())+np.r_[0,.013932,.017086,.018782]
def intersect(r):
 t=r[1]
 C,R=pose(t)
 CAMS[0]['T']=cameras(ctrl.poses(np.r_[q(t),ctrl.target(Q,WIDTH)[6]]))['wrist']
 o,u=ray(0,r[4:6]-.5+OFF[0]);pos=o+u*((C-o)@R[:,2]+.020)/(u@R[:,2])
 return pos,(pos-C)@R
for t in hits[-7:]:
 row=det[np.argmin(abs(det[:,1]-t))]
 print('contact',t.round(4),'conf',row[8].round(2),'local_w', (intersect(row)[1]*1000).round(1),'world',(intersect(row)[0]*1000).round(1))
j=np.argmax(det[:,8]*(abs(det[:,1]-129.73)<.03));r=det[j];print('det',r[:9],intersect(r))
C,R=pose(r[1]);print('center',C,'rot',R)
for z0 in [0,.005,.010,.020,-.005]:
 o,u=ray(0,r[4:6]-.5+OFF[0]);pos=o+u*((C-o)@R[:,2]+.020+z0)/(u@R[:,2]);print(z0,(1000*(pos-C)@R).round(2))
for tt in [129.235,129.4,129.5,129.56,129.61,129.66,129.71,129.73,129.85,129.95,130.03,130.09]:
 a=fc[np.argmin(abs(fc[:,0]-tt))]
 print(tt, 'f',int(a[1]),'dest',((a[4:6]+(FACE+SHIFT)[:2])*1000).round(1),'bat',(pose(tt)[0]*1000).round(1),'v',((pose(tt+.01)[0]-pose(tt-.01)[0])/.02).round(2))

from itertools import combinations
for ids in [(0,1),(0,2),(1,2),(0,1,2)]:
 rays=[ray(i,r[4+5*i:6+5*i]-.5+OFF[i]) for i in ids]
 A=np.array([np.eye(3)-np.outer(v,v) for o,v in rays])
 loc=np.linalg.solve(A.sum(0),sum(a@o for a,(o,v) in zip(A,rays)))
 print(ids, 'world', (loc*1000).round(2),'local',((loc-C)@R*1000).round(2),'resid mm',[round(float(np.linalg.norm(a@(loc-o))*1e3),1) for a,(o,v) in zip(A,rays)])
for tm in [129.23,129.35,129.45,129.55,129.65,129.73,129.83,130.09]:
 i=np.argmin(abs(p[:,0]-tm));print(p[i].round(4))
print('wrist valid',[(tm,((det[:,1]>tm)&(det[:,1]<tm+.1)&(det[:,8]>.25)).sum()) for tm in np.arange(129.2,129.8,.1)])
