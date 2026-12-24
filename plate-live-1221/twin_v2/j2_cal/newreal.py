import numpy as np,csv
from pathlib import Path
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from sorbonne.model import fk,cameras
from fusion import ray,OFF,CAMS,view
from projection import project
from plate import attach
w=Path('twin_v2/j2_cal')
left=w.parent/'left_v8'
def read(name):
 d=Path('logs')/name
 a=np.load(d/'rally.npz')
 ep=float((d/'epoch.txt').read_text())
 st=a['steps'];st[:,0]-=st[np.flatnonzero(st[:,1]>0)[0],0]-a['forecasts'][0,0]
 b=np.fromfile(d/'detections.bin').reshape(-1,19)
 ts=b[:,1:4]-ep-np.array([.0139322354,.0170856425,.0187821221])
 return b,ts,ep,st
def fit(name):
 b,ts,ep,st=read(name)
 idx=(b[:,18]>.32)&(b[:,16]>9)&(b[:,16]<28)&(b[:,14]>65)&(b[:,14]<290)
 ids=np.where(idx)[0]
 hits=ids[find_peaks(b[ids,15],distance=10,prominence=55)[0]]
 t=ts[ids,2]
 det=b[:,4:].reshape(-1,3,5)
 # right and wrist only
 links=fk(st[np.searchsorted(st[:,0],ts[:,0]).clip(0,len(st)-1),3:9],180)
 obs=[]
 for i in range(len(b)):
  for j in (0,2):
   box=det[i,j];uv=view(j,box)
   if uv is None or box[4]<.4:continue
   if j==0:
    if not 19<box[2]<46:continue
    CAMS[0]['T']=cameras({k:m[i] for k,m in links.items()})['wrist']
   elif not idx[i]:continue
   o,u=ray(j,uv)
   obs.append((ts[i,j],j,o,u))
 T,J,O,U=map(np.asarray,zip(*obs))
 off,B=attach(**dict(np.load(Path('logs')/name/'mount.npz')))
 result=[]
 for ix in hits[1:]:
  tm=ts[ix,2]
  use=abs(T-tm)<.127
  t,j,o,u=T[use],J[use],O[use],U[use]
  if len(t)<10 or sum(j==0)<3 or sum(j==2)<6:continue
  M=np.eye(3)-u[:,:,None]*u[:,None,:]
  def err(z):
   h=t-tm-z[0]
   a=z[1:4]+np.minimum(0,h)[:,None]*z[4:7]+np.maximum(0,h)[:,None]*z[7:10]
   a[:,2]-=np.where(h<0,4.62,5.18)*h*h
   return (M@(a-o)[:,:,None]).reshape(-1)
  z=np.r_[0.,.10,-.98,.232,0.,0.,-2.35,0.,0.,2.45]
  z=least_squares(err,z,loss='soft_l1',f_scale=.005,max_nfev=30).x
  z=least_squares(err,z,loss='cauchy',f_scale=.003,max_nfev=20).x
  e=np.linalg.norm(err(z).reshape(-1,3),axis=1)
  at=tm+z[0]
  W=fk(st[np.argmin(abs(st[:,0]-at)),3:9],180)['tool0'][0]
  p=(W[:3,:3]@B).T@(z[1:4]-W[:3,3]-W[:3,:3]@off)
  good=(e<.012)
  if abs(z[0])>.065 or not -4<z[6]<-1 or not 1<z[9]<4 or np.median(e)>.006 or np.max(abs(z[[4,5,7,8]]))>1.2:continue
  if sum(good&(j==0))<3 or sum(good&(j==2))<6 or min(sum(good&(t<at)),sum(good&(t>=at)))<4:continue
  result.append([at,*z[1:4],*p,np.median(e),sum(good&(j==0)),min(abs(t[(j==0)&good]-at)),*z[4:]])
 np.save(w/('ref-'+name+'.npy'),np.array(result).reshape(-1,16))
 print(name,len(hits)-1,len(result),flush=True)
 return len(hits)-1,len(result)
for n in ['real-1798117898889058171','real-1798118093625869651']:
 fit(n)
 a=np.load(Path('logs')/n/'rally.npz');fc=a['forecasts'];r=np.load(w/('ref-'+n+'.npy'))
 i=np.searchsorted(fc[:,0],r[:,0]-.15,side='right')-1
 valid=(i>=0)&(r[:,0]-fc[i,0]<.19)&(fc[i,3]-fc[i,0]>.07)
 e=1e3*(fc[i,4:6]+[.1,-.98]-r[:,1:3])
 print('valid',valid.sum(),'median',np.median(e[valid],0),'r',np.percentile(np.linalg.norm(e[valid],axis=1),[50,95]),'last hits',np.round(r[-3:,[0,4,5,10,11,13,14]],4),'last errors',e[-3:].round(1))
