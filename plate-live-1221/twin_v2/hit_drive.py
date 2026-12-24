from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from scipy.signal import lfilter
g=Path('../policy125/runs/plate150-B1fZC4Ct')
exec('def sim('+ (g/'identify.py').read_text().split('def sim(')[1].split('def residual(')[0])
old=np.median([r['params'] for r in json.load(open(g/'drives.json'))],axis=0)
print('old',old)
res={}
for tag in ['6126','6200','6313','6352']:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 s=np.load(d/'rally.npz')['steps'];s=s[max(0,np.where(s[:,1]>0)[0][0]-10):]
 q=s[:,3:9];v=s[:,9:15];u=s[:,15:21]
 def err(p):
  x,dx=sim(u,q[0],p)
  return np.c_[x-q,(dx-v)*.033].flatten()*1000
 a=least_squares(err,old,bounds=([7,.2,0],[100,2,12])).x
 def rms(p):return np.sqrt(np.mean((sim(u,q[0],p)[0]-q)**2))*1000
 def lag(x):return np.argmin([np.mean((x[k:]-u[:-k])**2) for k in range(1,21)])*8+8
 from sorbonne.model import fk
 from scipy.interpolate import CubicSpline
 m=np.load('twin_v2/mount'+tag+'.npz')
 rec=np.load('twin_v2/'+tag+'.npz')
 rows=np.load(d/'rally.npz')
 steps=rows['steps']
 clock=steps[:,0]-steps[np.where(steps[:,1]>0)[0][0],0]+rows['forecasts'][0,0]
 time=clock[-len(s):]
 def vz(x):
  T=fk(x,int(rec['pre']))['tool0']
  pos=T[:,:3,3]+T[:,:3,:3]@m['off']
  return CubicSpline(time,pos[:,2])(rec['records'][1:,1],1)
 w=vz(q);y=vz(sim(u,q[0],old)[0]);v2=vz(sim(u,q[0],[17.256,.304,.527])[0])
 print(tag,'real old new m/s',np.stack([w,y,v2],1).round(3))
 res[tag]=np.stack([w,y,v2],1)
r=np.vstack([res[k] for k in ['6200','6313','6352']])
print('mae holdout',np.mean(abs(r[:,1:]-r[:,:1]),axis=0))
