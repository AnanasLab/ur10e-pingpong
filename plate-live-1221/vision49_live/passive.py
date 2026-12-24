exec(open('analysis/contact_fit.py').read().split('rows=[]')[0])
base=attach(Q,FACE,np.eye(3))[1]
import contextlib,io
bt=[1e6]
times=dict(zip('3033 3265 3329 3367 3405 3442 3478 3522 3951 4522 5655 6126 6164 6200 6313 6352 7305 7361 7398'.split(),[-.65,-1.06,-1.07,-.82,-.51,-.73,-.77,-.42,-.54,-.54,-.69,-1.12,-.18,-.104,-.71,-1.13,-.49,-.49,-.70]))
def solve(obs,tm,w,skip=.012):
 rr=[r for r in obs if skip<abs(r[0]-tm)<w]
 if len(rr)<14:return
 tt,j,o,u=map(np.asarray,zip(*rr));M=np.eye(3)-u[:,:,None]*u[:,None,:]
 def err(z):
  h=tt-tm-z[0]
  v=np.where((h<0)[:,None],z[4:7],z[7:10])
  g=np.array([0.,0.,-9.81]);mid=v+.3333*h[:,None]*g
  a=z[1:4]+v*h[:,None]+.5*h[:,None]**2*(g-.12*mid*np.linalg.norm(mid,axis=1)[:,None])
  return (M@(a-o)[:,:,None]).reshape(-1)
 z=np.r_[0,O+[0,0,.02],0,0,-2.5,0,0,2.1]
 for loss,scale in [('soft_l1',.008),('cauchy',.004)]:
  z=least_squares(err,z,loss=loss,f_scale=scale).x
 e=np.linalg.norm(err(z).reshape(-1,3),axis=1)
 return z,np.median(e)*1000,sum((e<.012)&(tt<tm)),sum((e<.012)&(tt>tm))
def angle(z):
 dv=z[7:]-z[4:7];return np.degrees(np.arctan2(dv[:2],dv[2]))
from plate import *
import sorbonne.model as m
from relative_plate import register,correct_normal
import cv2 as cv
base=attach(Q,FACE,np.eye(3))[1]
def tool(q):return ctrl.poses(ctrl.target(Q,.0383) * np.r_[np.zeros(6),1]+np.r_[q,0])['tool0']
def ang(R):return np.round(np.degrees(np.arctan2(R[:2,2],R[2,2])),3)
def frame(d):
 ims=[None]
 for k,l in [('left',64),('right',266)]:
  cap=cv.VideoCapture(str(d/(k+'.mp4')));cap.set(1,45)
  ims.append(np.median([cap.read()[1][:320,l:l+320,::-1] for _ in range(13)],axis=0).astype('uint8'))
  cap.release()
 return correct_normal(ims,np.eye(3))

rows=[]
for d in sorted(Path('logs').glob('real-*')):
 if not (d/'rally.npz').exists():continue
 tag=d.name[11:15];a=np.load(d/'rally.npz');s=a['steps'];p=a['points']
 if not len(p):continue
 raw=np.fromfile(d/'detections.bin').reshape(-1,19)
 first=np.where(s[:,1]>0)[0];t0=s[first[0],0] if first.size else s[-1,0]
 t=s[:,0]-t0;qt=CubicSpline(t,s[:,3:9])
 G=ctrl.poses(np.r_[qt(-.12),jaw])['tool0'][:3,:3]@base
 off,B=attach(**dict(np.load(d/'mount.npz')))
 t1=raw[-1,0]+t[-1]*0-(s[-1,0]-t0)
 lags=np.array(json.load(open('plate_lag_v2.json'))['lag_seconds'])
 det=raw.copy();det[:,:4]-=t1+np.r_[0,lags]
 if tag not in times:continue
 tm=times[tag];hits=np.array([tm]);det=det[np.abs(det[:,0]-tm)<.32]
 qt=lambda t:s[np.argmin(abs(s[:,0]-(t0-.13))),3:9]
 with contextlib.redirect_stdout(io.StringIO()):obs=rays()
 z,e,n1,n2=solve(obs,tm,.20)
 allfit=np.array([angle(solve(obs,tm+z[0],w)[0]) for w in [.14,.16,.18,.20,.22]])
 z,e,n1,n2=solve(obs,tm+z[0],.20)
 g=G[:2,2]*57.3
 theta=angle(z)
 rows.append([int(tag),*g,*theta,*z[4:10],*np.ptp(allfit,axis=0),e,n1,n2])
 sides=[r for r in obs if r[1]!=0]
 rs=solve(sides,tm,.20)

 edge=np.full(2,np.nan)
 if (d/'left.mp4').exists() and tag not in ['3951','4522','5655']:
  try:edge=ang(frame(d))
  except RuntimeError:pass
 rows[-1].extend([*(angle(rs[0]) if rs else [np.nan]*2),*edge])
 print(tag, 'cam',edge,'impulse',theta.round(2),'diff',(theta-edge).round(2)) if np.isfinite(edge[0]) else None
r=np.array(rows)

def rms(x):return np.sqrt(np.mean(x*x,axis=0)).round(3)
ok=np.isfinite(r[:,-1]);d=r[ok];delta=d[:,3:5]-d[:,-2:]
print('medians',np.median(delta[:5],0),np.median(delta[-3:],0))
for a in [r,r[:11],d]:
 print('gripper',np.median(a[:,3:5]-a[:,1:3],0),np.corrcoef(a[:,1],a[:,3])[0,1],np.corrcoef(a[:,2],a[:,4])[0,1])
print('all edge',np.median(delta,axis=0))
for sel in [slice(-3,None),slice(None,5)]:
 u=d[sel]
 for dx in [0,.4]:
  out=u[:,8:10]+(u[:,10]-u[:,7])[:,None]*np.deg2rad([dx,0])
  print(dx,'out',out.round(3),'rms',rms(out),'drift',np.round(np.mean(abs(out)*.45,axis=0)*1000,1))
print('sides',np.round(d[:,16:18]-d[:,-2:],2))
print('v3 frame shear',np.degrees(np.arctan(.032)))
