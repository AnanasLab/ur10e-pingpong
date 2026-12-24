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
 print(tag,a.round(3),rms(old),rms(a),'lag',lag(q),lag(sim(u,q[0],old)[0]),lag(sim(u,q[0],a)[0]))
 res[tag]=list(a)
 y=np.load(d/'rally.npz');bb=y['feedback'];allq=y['steps'][:,3:9]
 match=np.argmin(((bb[:,1:7]-q[len(q)//2])**2).sum(1))
 idx=np.arange(len(q))*4+match-(len(q)//2)*4
 p0=np.array([17.256,.304,.527])
 idx0=np.clip(idx,0,len(bb)-1)
 print('same RTDE',np.mean((bb[idx0,1:7]==q).all(1)), 'test',rms(p0))
 print('feedback RMS mrad',np.sqrt(np.mean((bb[idx0,1:7]-sim(u,q[0],p0)[0])**2))*1000)

