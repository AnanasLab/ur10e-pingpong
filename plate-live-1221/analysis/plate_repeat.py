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
from align import estimate,tilt,OFF
from scipy.spatial.transform import Rotation
poses=[];baseline=None
for d in ds:
 read(d);get()
 ts=np.linspace(.15,1.3,9)
 vs0=[vid(d,name,ts,None) for name in ['wrist','left','right']]
 im=cv2.cvtColor(vs0[0][0],cv2.COLOR_BGR2GRAY)
 if baseline is None:
  baseline=im;mask=np.zeros_like(im);mask[160:205,128:294]=255
  seeds=cv2.goodFeaturesToTrack(im,60,.01,6,mask=mask)
 pts,status,_=cv2.calcOpticalFlowPyrLK(baseline,im,seeds,None,winSize=(13,13),maxLevel=1)
 motion=np.linalg.norm(pts-seeds,axis=-1)[status>0]
 results=[]
 for ti,ims in zip(ts,zip(*vs0)):
  wrist(ti);x,R=pose(qt(ti))
  res=estimate([im[:k,u:u+k,::-1] for im,k,(u,_) in zip(ims,[240,320,320],OFF)],x,R)
  if res:results.append([tilt(res[1]),*1000*(res[0]-x)])
 z=np.array(results)
 print(tag,'tilt med,min,max',np.round([np.median(z[:,0]),min(z[:,0]),max(z[:,0])],2),'center diff mm',np.median(z[:,1:],0).round(1),'wrist motion',np.median(motion).round(2),'n',len(motion))
 poses.append(B[:,2])
print('max normal diff',np.degrees(np.arccos(np.min(np.array(poses)@np.array(poses).T))))
