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
from fusion import OFF,ray
for f in files:
 if not (f.parent/'left.mp4').exists() or not read(f):continue
 epoch=float((d/'epoch.txt').read_text())
 times={'3951':[8.32,8.52,8.75,8.96,9.17],'4522':[21.10,21.48,21.75,21.94,22.17,22.32]}[tag]
 cols=[]
 for j,name in enumerate(['wrist','left','right']):
  cap=cv2.VideoCapture(str(d/(name+'.mp4')))
  stamps=np.loadtxt(d/(name+'.csv'),skiprows=1,delimiter=',')[:,2]-epoch-[.070,.0673,.0805][j]
  rows=[]
  for ti in times:
   k=np.argmin(abs(stamps-ti));cap.set(1,int(k));_,im=cap.read()
   u,v=OFF[j];w=240 if not j else 320
   im=im[v:v+w,u:u+w].copy()
   rows.append(cv2.resize(im,(240,240)))
   x,A=pose(q(ti));print(tag,ti,name,round(stamps[k]-ti,3),((x-FACE-SHIFT)*1000).round(),(A[:2,2]*57).round(1)) if not j else None
  cols.append(np.vstack(rows))
 cv2.imwrite('analysis/'+tag+'.jpg',np.hstack(cols))

