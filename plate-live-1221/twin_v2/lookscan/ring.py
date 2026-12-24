from pathlib import Path
import numpy as np
from scipy.signal import lfilter
from sorbonne.model import fk
g=Path('../policy125/runs/plate150-B1fZC4Ct')
exec('def sim('+ (g/'identify.py').read_text().split('def sim(')[1].split('def residual(')[0])
for ms in [35,50,60,65,70,75,80,85,90,95,100]:
 a=(ms-35)/45
 r=[]
 for tag in ['6126','6200','6313','6352']:
  d=next(Path('logs').glob('real-179788'+tag+'*'))
  s=np.load(d/'rally.npz')['steps']
  u=s[:,15:21]
  k=np.flatnonzero(np.max(abs(np.diff(u,axis=0)),1)>1.e-7)[-1]+1
  m=np.load('twin_v2/mount'+tag+'.npz')
  rec=np.load('twin_v2/'+tag+'.npz')
  def xyz(x):
   T=fk(x,int(rec['pre']))['tool0']
   return T[:,:3,3]+T[:,:3,:3]@m['off']
  q,v=sim(np.vstack([u[:k+1],np.tile(u[k],(100,1))]),s[0,3:9],[17.256-.223*a,.304+.389*a,max(0,.527-.382*a)])
  delta=xyz(q[k:])-xyz(u[k:k+1])
  err=np.linalg.norm(delta,axis=1)*1000
  r.append([err[13:51].max(),np.sqrt(np.mean(err[13:51]**2)),np.abs(delta[13:51,2]).max()*1000,np.max(abs(v[k+13:k+51]))])
 print(ms,np.median(r,axis=0).round(3),np.array(r)[:,0].round(2))
