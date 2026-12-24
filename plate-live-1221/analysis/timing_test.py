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
from fusion import Tracker
from plate_ballistic import Ballistic
base=np.array([.070,.0673,.0805])
def replay(mask,shift):
 tr=Tracker();bf=Ballistic(base-lags,O);pts=[];fl=[];go=None;v=[]
 for row in det:
  ts=row[1:4]+lags-base
  if ts.min()<0 or ts[0]>bt[-1]:continue
  boxes=row[4:].reshape(3,5).copy()
  if mask and np.linalg.norm(boxes[1,:2]-[262,126])<6:boxes[1,4]=0
  wrist(ts[0]+shift)
  hit=tr.push(ts,boxes[:,4]<=0,boxes)
  if hit is not None:pts.append(hit)
  rays=[(ts[j]+shift,j,*ray(j,uv)) for j,box in enumerate(boxes) if (uv:=view(j,box)) is not None]
  if hit:hit=(hit[0]+shift,*hit[1:])
  plan=bf.push(rays,hit)
  if len(fl)<bf.flight:fl.append(bf.start)
  if plan is not None:
   if go is None:
    first=min(pts,key=lambda x:abs(x[0]-bf.start))[1]-O
    go=np.round(first*1e3).astype(int)
   v.append([row[0],*plan[4],plan[3]])
 return go,np.array(fl),np.array(v)
import csv
rows=list(csv.DictReader(open('analysis/impacts.csv')))
out=[]
for d in ds:
 read(d);get()
 if not len(fc):continue
 leave=np.median([v for key,v in zip(['6126','6200','6313','6352'],[.0565,.0465,.0565,.0595]) if key!=tag])
 for k,(mask,shift) in enumerate([(False,0),(True,0),(False,leave),(True,leave)]):
  go,fl,v=replay(mask,shift)
  for r in rows:
   if r['run']!=tag or r['hit']=='1':continue
   at=float(r['time']);old=v[v[:,0]<=at-.16]
   if not len(old):continue
   x,R=pose(qt(at));target=(x-O+R@np.array([float(r['x']),float(r['y']),.02]))[:2]
   err=(old[-1,1:3]-target)*1000
   out.append([k,tag,r['hit'],*err,(old[-1,3]-at)*1000])
for k in range(4):
 z=np.array([r[3:] for r in out if r[0]==k])
 print(k,len(z),np.median(abs(z),axis=0).round(1),np.median(np.linalg.norm(z[:,:2],axis=1)).round(1),np.percentile(abs(z),90,axis=0).round(1))
with open('analysis/replay_errors.csv','w') as f:
 w=csv.writer(f);w.writerow(['mode','tag','hit','dx_mm','dy_mm','dt_ms']);w.writerows(out)

