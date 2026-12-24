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
from ballistic import Ballistic,arrays,fit
from scipy.optimize import minimize
import json
runs={}
arcs=[]
for f in files:
 if not read(f):continue
 stream=load_data()
 hits=p[mins[p[mins,3]<.33],:4]
 runs[tag]=(stream,hits)
 for low,high in zip(hits,hits[1:]):
  rays=[r for _,rr,*_ in stream for r in rr if low[0]+.035<r[0]<high[0]-.035]
  if len(rays)>10 and len(set(r[1] for r in rays))>=2:arcs.append((tag,arrays(rays)))
def delta(x):return (np.r_[x,0]-sum(x)/3)*.001
def loss(x,skip):
 err=[]
 for name,data in arcs:
  if name!=skip:
   _,e=fit(data,delta(x))
   err.append(np.mean(np.sqrt(25+(e**2).sum(1)*1e6)))
 return np.mean(err)
def calibrate(skip):
 opt=minimize(loss,[0.,0.],args=(skip,),method='BFGS',tol=.00001)
 return delta(opt.x)
dt=calibrate('')
print('all',dt*1000,(lags-dt)*1000,len(arcs))
rows=[]
for name,(stream,hits) in runs.items():
 if len(hits)<2:continue
 corr=calibrate(name)
 print(name,(corr*1000).round(2))
 ab=[Ballistic(dd,O) for dd in [np.zeros(3),corr]]
 log=[]
 tr=Tracker();est=Estimator(q(i0))
 for tm,rr,flight,old,hit,ts,bx,T in stream:
  CAMS[0]['T']=T
  z=tr.push(ts+corr,bx[:,4]<=0,bx)
  if z is not None:est.update(dict(updates=[dict(ball=(z[0],z[1]-SHIFT,z[2]))]))
  plans=[old]+[b.push(rr,hit) for b in ab]
  log.append((tm,plans+[est.plan],ab[-1].start))
 for i,r in enumerate(hits[1:]):
  end=r[0];target=r[1:3]-O[:2]
  near=[ray for _,rr,*_ in stream for ray in rr if ray[1]==0 and abs(ray[0]-end)<.024]
  wrist=None
  if near:
   tt,j,o,u=min(near,key=lambda x:abs(x[0]-end))
   wrist=(o+u*(r[2]-o[1])/u[1]-O)[0]
  for horizon in [200,160,100]:
   plans,last=[(pp,k) for tm,pp,k in log if tm<=end-horizon*.001][-1]
   if last is None or abs(last-hits[i,0])>.05 or plans[2] is None:print('early',name,i,horizon,last,hits[i,0],end,[(round(tm,3),k) for tm,pp,k in log if tm>end-.25 and tm<end-.15])
   xy=np.array([pp[4] if pp else [np.nan]*2 for pp in plans])
   if horizon==160:print(i+1,round(end,3),np.round(target*1e3),None if wrist is None else round(wrist*1000),np.round(xy[:,0]*1000))
   rows.append([name,i+1,horizon,*target,wrist,*xy.ravel()])
import csv
with open('analysis/errors.csv','w') as f:
 w=csv.writer(f);w.writerow('run hit horizon_ms x y wrist_x old_x old_y filter_x filter_y corrected_x corrected_y lagonly_x lagonly_y'.split());w.writerows(rows)
for horizon in [200,160,100]:
 z=np.array([r[3:] for r in rows if r[2]==horizon],float)
 xy=z[:,3:].reshape(-1,4,2)
 err=np.abs(xy-z[:,:2,None].transpose(0,2,1))*1000
 we=np.abs(xy[:,:,0]-z[:,2,None])*1000
 print('paired medians',np.nanmedian(err[np.isfinite(err[:,2,0])],0).round(1),'improved',np.sum(err[:,2,0]<err[:,0,0]))
 print(horizon,'valid',np.isfinite(err[:,:,0]).sum(0),'median',np.nanmedian(err,0).round(1),'p90',np.nanpercentile(err,90,axis=0).round(1),'wrist',np.isfinite(we[:,0]).sum(),np.nanmedian(we,0).round(1),'over', (err[:,:,0]>75).sum(0))
json.dump(dict(lag_seconds=(lags-dt).tolist(),delta_seconds=dt.tolist()),open('analysis/lag.json','w'))

