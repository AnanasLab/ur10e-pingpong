import cv2,numpy as np,json
from pathlib import Path
from plate import attach,ctrl,Q,WIDTH,FACE,SHIFT
from scipy.signal import find_peaks
jaw=ctrl.target(Q,WIDTH)[6];O=FACE+SHIFT
def pose(q):
 T=ctrl.poses(np.r_[q,jaw])['tool0']
 return T[:3,3]+T[:3,:3]@off,T[:3,:3]@B
def read(d):
 global tag,s,p,a,m,b,off,B,epoch,fc,t
 tag=d.name[11:15];a=np.load(d/'rally.npz');s=a['steps'];p=a['points'];fc=a['forecasts'];m=np.load(d/'mount.npz');b=a['feedback']
 off,B=attach(**dict(m));epoch=float((d/'epoch.txt').read_text())
 t=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0] if len(fc) else 1.36)
def vid(d,name,times,sz):
 stamps=np.loadtxt(d/(name+'.csv'),skiprows=1,delimiter=',')[:,2]-epoch-[.070,.0673,.0805][['wrist','left','right'].index(name)]
 cap=cv2.VideoCapture(str(d/(name+'.mp4')));out=[];k=-1
 for ti in times:
  j=np.argmin(abs(stamps-ti))
  while k<j:cap.grab();k+=1
  ok,im=cap.retrieve()
  if not ok:im=np.zeros((240,424,3),np.uint8)
  if sz:im=cv2.resize(im,sz)
  cv2.putText(im,tag+' %.2f'%stamps[k],(3,14),0,.41,(0,255,255),1,cv2.LINE_AA)
  out.append(im)
 cap.release();return out
ds=[d for d in sorted(Path('logs').glob('real-*')) if '6126'<=d.name[11:15]<='6352']
from fusion import view,ray,OFF
from projection import CAMS,project
from sorbonne.model import cameras
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
lags=np.array(json.load(open('plate_lag.json'))['lag_seconds'])
def get():
 global qt,ref,det,hits,bt,vs
 bt=b[:,0]-b[0,0]+t[0];qt=CubicSpline(bt,b[:,1:7]);vs=CubicSpline(bt,b[:,7:13]);ref=CubicSpline(t,s[:,15:21])
 det=np.fromfile(d/'detections.bin').reshape(-1,19);det[:,:4]-=epoch+np.r_[0,lags]
 hits=p[find_peaks(-p[:,3],prominence=.065,distance=7)[0],0]
def wrist(tm):
 CAMS[0]['T']=cameras(ctrl.poses(np.r_[qt(tm),jaw]))['wrist']
from align import CORNERS
from scipy.optimize import minimize_scalar
for d in ds:
 read(d);get()
 if not len(fc):continue
 for j,name in [(1,'left'),(2,'right')]:
  times=np.loadtxt(d/(name+'.csv'),skiprows=1,delimiter=',')[:,2]-epoch-lags[j]
  cap=cv2.VideoCapture(str(d/(name+'.mp4')))
  def pp(at):
   x,R=pose(qt(at));return project(x+CORNERS@R.T,j)
  k0=np.searchsorted(times,hits[0]-.10);cap.set(1,int(k0))
  track=[];tt=[]
  for k in range(k0,len(times)):
   if times[k]>min(bt[-1]-.08,t[-1]+.3):break
   ok,im=cap.read()
   if not ok:break
   gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
   if k==k0:corn=pp(times[k]).astype('float32')
   else:corn,st,err=cv2.calcOpticalFlowPyrLK(prev,gray,corn,None,winSize=(17,17),maxLevel=2)
   prev=gray;track.append(corn.copy());tt.append(times[k])
  cap.release()
  tt=np.array(tt);grid=np.arange(tt[0]-.13,tt[-1]+.13,.004)
  pred=CubicSpline(grid,np.array([pp(ti) for ti in grid]),axis=0)
  track=np.array(track)
  def loss(delta,m=0):
   diff=track-pred(tt+delta)
   return np.median(np.linalg.norm(diff-np.median(diff,axis=0),axis=-1))
  shift=minimize_scalar(loss,bounds=(-.10,.10),method='bounded').x
  print(tag,name,round(shift*1000),round(loss(0),2),round(loss(shift),2))

