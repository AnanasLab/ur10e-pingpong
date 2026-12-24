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
for t in hits[-12:]:
 a,c=fit(t,-1),fit(t,1)
 h=(c[1,2]-a[1,2])/(a[0,2]-c[0,2])
 t0=t+h;pos,R=pose(t0)
 ball=(c[1]+a[1]+(c[0]+a[0])*h)/2
 rel=R.T@(ball-pos)
 f=fc[np.argmin(abs(fc[:,0]-t0+.15))]
 print('%.3f'%t0,int(f[1]),'rel',np.round(rel*1000,1),'pos',np.round(pos*1e3),'in/out',a[0].round(2),c[0].round(2),'tilt',np.degrees(R[:2,2]).round(1),'err150',np.round((f[4:6]+(FACE+SHIFT)[:2]-ball[:2])*1000))

