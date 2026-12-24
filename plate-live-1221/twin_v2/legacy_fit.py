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
lags=np.array(json.load(open('twin_v2/legacy_lag.json'))['lag_seconds'])
def get():
 global qt,ref,det,hits,bt,vs
 bt=b[:,0]-b[0,0]+t[0];qt=CubicSpline(bt,b[:,1:7]);vs=CubicSpline(bt,b[:,7:13]);ref=CubicSpline(t,s[:,15:21])
 det=np.fromfile(d/'detections.bin').reshape(-1,19);det[:,:4]-=epoch+np.r_[0,lags]
 hits=p[find_peaks(-p[:,3],prominence=.065,distance=7)[0],0]
def wrist(tm):
 CAMS[0]['T']=cameras(ctrl.poses(np.r_[qt(tm),jaw]))['wrist']
def rays():
 obs=[];fp=[]
 for row in det:
  if row[0]>bt[-1]+.05:continue
  for j,box in enumerate(row[4:].reshape(3,5)):
   uv=view(j,box)
   if uv is None:continue
   tm=row[j+1]
   if j==1 and np.linalg.norm(box[:2]-[262,126])<6:
    fp.append(tm);continue
   if j==0:wrist(tm)
   o,u=ray(j,uv)
   obs.append((tm,j,o,u))
 print(tag,'false',len(fp),'of',len(det),'near',sum(min(abs(hits-ti),default=1)<.05 for ti in fp))
 return obs
def model(z,h,k):
 # First order vertical drag from an initial velocity, numerically integrated.
 a=z[:3]+h[:,None]*z[3:];a[:,2]-=4.905*h*h
 u=np.linspace(0,1,11)
 v=z[5]-9.81*h[:,None]*u
 a[:,2]-=k*h*h*np.trapezoid((1-u)*v*abs(v),u,axis=1)
 return a
def arc(tm,sgn,k=.12,window=.18):
 r=[x for x in obs if .023<(x[0]-tm)*sgn<window]
 if len(r)<9:return
 tt,j,o,u=map(np.asarray,zip(*r));M=np.eye(3)-u[:,:,None]*u[:,None,:]
 h=tt-tm
 def err(z):
  a=model(z,h,k)
  return (M@(a-o)[:,:,None]).reshape(-1)
 z=np.r_[pose(qt(tm))[0]+[0,0,.02],0,0,2*sgn]
 z=least_squares(err,z,loss='soft_l1',f_scale=.005).x
 z=least_squares(err,z,loss='cauchy',f_scale=.004).x
 e=np.linalg.norm(err(z).reshape(-1,3),axis=1)
 return z,np.median(e),len(r),sum(e<.015)
def impact(tm,k=.12,w=.18):
 r1=arc(tm,-1,k,w);r2=arc(tm,1,k,w)
 if r1 is None or r2 is None:return
 a,e1,_,n1=r1;c,e2,_,n2=r2
 h=(a[2]-c[2])/(c[5]-a[5]);at=tm+h
 A=model(a,np.array([h]),k)[0];C=model(c,np.array([h]),k)[0]
 v1=a[3:]+[0,0,-9.81*h];v2=c[3:]+[0,0,-9.81*h]
 ball=(A+C)/2
 def calc(ti):
  x,R=pose(qt(ti));n=R[:,2];v=vs(ti)
  f=ctrl.poses(np.r_[qt(ti),jaw]);J=ctrl.jac(f)
  vel=J[:3]@v+np.cross(J[3:]@v,ball-f['tcp'][:3,3])
  vn=n@vel
  return (v2@n-vn)/(vn-v1@n),vn,v1@n,v2@n,(ball-x)@n-.02,*(R.T@(ball-x))[:2]
 ans=calc(at)
 return [at,*ans,np.linalg.norm(A-C),e1,e2,n1,n2,calc(at-.015)[0],calc(at+.015)[0]]
from scipy.optimize import minimize_scalar
import csv
rows=[]
for d in ds:
 read(d);get()
 if not len(fc):continue
 sub=t>hits[0];tt=t[sub];refv=ref(tt,1);actual=vs(tt)
 lag=minimize_scalar(lambda delay:np.mean((ref(tt-delay,1)-actual)**2),bounds=(0,.13),method='bounded').x
 print(tag,'servo ms',round(lag*1000),'rms',np.round([np.sqrt(np.mean((ref(tt-delay,1)-actual)**2)) for delay in (0,lag)],3),'sync',abs(qt(t)-s[:,3:9]).max())
 shift=dict(zip(['6126','6200','6313','6352'],[.056,.047,.056,.059]))[tag]
 det[:,1:4]+=shift;hits+=shift;obs=rays()
 for i,ti in enumerate(hits):
  v=impact(ti)
  if not v:continue
  at=v[0];x,R=pose(qt(at))
  z=ref(at);x0,R0=pose(z)
  dz=np.array([pose(ref(at+h))[0][2] for h in [-.002,.002]])
  pr=fc[fc[:,0]<at-.16]
  early=pr[-1,3]-at if len(pr) else np.nan
  variants=[impact(ti,k,w) for k,w in [(0,.18),(.12,.145),(.12,.205)]]
  extra=[r[1] if r else np.nan for r in variants]
  print(i+1,np.round(v[:5],3),np.rint(np.array(v[5:9])*1000).astype(int),np.round(v[13:]+extra,2),round(early*1000,1))
  rows.append([tag,i+1,*v,*extra,early,np.diff(dz)[0]/.004,lag])
with open('analysis/impacts.csv','w') as f:
 w=csv.writer(f);w.writerow('run hit time e vn in out gap x y continuity residual_in residual_out count_in count_out e_minus15 e_plus15 e_nodrag e_145 e_205 early ref_vz lag'.split());w.writerows(rows)
for passive in (True,False):
 a=np.array([r[2:] for r in rows if (r[1]==1)==passive])
 print('passive',passive,len(a),np.round(np.nanmedian(a,0),3))

