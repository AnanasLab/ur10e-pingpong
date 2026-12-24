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
from fusion import ray,view,OFF
from scipy.optimize import least_squares,brentq
from flight import Estimator
def mm(x):return np.rint(1000*np.array(x)).astype(int)
O=FACE+SHIFT
def position(a,h):
 return a[:3]+h*a[3:]+np.array([0,0,-4.905*h*h])
def fit(start,end):
 obs=[]
 for row in det:
  for j in [1,2]:
   h=row[j+1]-start
   if h<.019 or row[j+1]>end-.019:continue
   b=row[4:].reshape(3,5)[j];uv=view(j,b)
   if uv is None:continue
   o,u=ray(j,uv)
   M=np.eye(3)-np.outer(u,u)
   obs.append((np.c_[M,M*h],M@(o+[0,0,4.905*h*h])))
 A,y=map(np.vstack,zip(*obs));y=y.ravel()
 r=least_squares(lambda a:A@a-y,np.linalg.lstsq(A,y,rcond=None)[0],loss='soft_l1',f_scale=.003)
 return r.x,np.median(np.linalg.norm(r.fun.reshape(-1,3),axis=1))*1000,len(obs)
def contact(a,start,end):
 def gap(ti):
  x,R=pose(q(ti));return (position(a,ti-start)-x)@R[:,2]-.02
 return brentq(gap,end-.09,end+.09)
def estimate(ti):
 e=Estimator(q(ti))
 e.update(dict(updates=[dict(ball=(r[0],r[1:4]-SHIFT,r[4])) for r in p if r[0]<ti-.08]))
 if e.plan:return e.flight,mm(e.plan[4]),round(e.plan[1][0],2),round(e.plan[3]-ti,3)
def stats(ti):
 x,R=pose(q(ti));h=.008
 v=(pose(q(ti+h))[0]-pose(q(ti-h))[0])/(2*h)
 z=pose(ref(ti));target=pose(raw(t[np.argmin(abs(t-ti))]))
 print(round(ti,3),'plate',mm(x-O),'tilt',(R[:2,2]*57).round(1),'speed',mm(v),'ref',mm(z[0]-O),'raw',mm(target[0]-O))
from sorbonne.model import cameras
from fusion import CAMS
def solve(dt0,dt1,dt2,verbose=False):
 obs=[]
 for row in det:
  for j,dt in enumerate([dt0,dt1,dt2]):
   h=row[j+1]+dt-start
   if h<.018 or h>end-start-.018:continue
   b=row[4:].reshape(3,5)[j];uv=view(j,b)
   if uv is None:continue
   if not j:CAMS[0]['T']=cameras(ctrl.poses(np.r_[q(h+start),jaw]))['wrist']
   o,u=ray(j,uv)
   M=np.eye(3)-np.outer(u,u)
   obs.append((np.c_[M,M*h],M@(o+[0,0,4.905*h*h]),j))
 A,y=map(np.vstack,list(zip(*obs))[:2]);y=y.ravel()
 r=least_squares(lambda a:A@a-y,np.linalg.lstsq(A,y,rcond=None)[0],loss='soft_l1',f_scale=.003)
 a=r.x
 if verbose:print('at',start,'res',np.round([np.median(np.linalg.norm(r.fun.reshape(-1,3)[np.array([j for _,_,j in obs])==k],axis=1))*1000 for k in range(3)],1),'start',mm(a[:3]-O),'v',mm(a[3:]),'end',mm(position(a,end-start)-O))
 return r.cost/len(obs),a
for f in files:
 if not (f.parent/'epoch.txt').exists() or not read(f):continue
 epoch=float((d/'epoch.txt').read_text())
 det=np.fromfile(d/'detections.bin').reshape(-1,19);det[:,:4]-=epoch+np.array([0,.070,.0673,.0805])
 times={'3951':[8.32,8.75,9.18],'4522':[21.10,21.48,21.94,22.34]}[tag]
 print(tag)
 for start,end in zip(times,times[1:]):
  solve(0,0,0,True)
  from scipy.optimize import minimize
  opt=minimize(lambda x:solve(*((np.r_[x,0]-np.mean(np.r_[x,0]))*.001))[0]*1e6,[0.,0.],method='Powell',bounds=[(-38,38)]*2)
  dt=(np.r_[opt.x,0]-np.mean(np.r_[opt.x,0]))
  print('dt',dt.round(1));solve(*(dt*.001),True)

