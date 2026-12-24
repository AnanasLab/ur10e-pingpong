from pathlib import Path
import numpy as np
from sorbonne.model import fk
root=Path('twin_v2/lookscan')
for w in ('final','best','720'):
 for ms in (35,60,70,75,80,85,90,100):
  l=[]
  for file in sorted(root.glob(f'scan-*-{w}-{ms}.npy')):
   tag=file.name.split('-')[1]
   m=np.load(root.parent/f'mount{tag}.npz');pre=int(np.load(root.parent/'6126.npz')['pre'])
   x=np.load(file);t=x[:,0]
   T=fk(x[:,1:7],pre)['tool0'];p=T[:,:3,3]+T[:,:3,:3]@m['off']
   v=x[:,-1];hits=np.where((v[1:]>0)&(v[:-1]<0))[0]+1
   if len(hits)<2:continue
   j=hits[1]
   vel=np.gradient(p,.008,axis=0);acc=np.gradient(vel,.008,axis=0);jerk=np.gradient(acc,.008,axis=0)
   k=slice(j,j+25)
   rms=lambda a:np.sqrt((a[k]**2).sum(1).mean())
   l.append([vel[j,2],rms(acc),rms(jerk),np.abs(acc[k,2]).max()])
  if len(l)==4:print(w,ms,*np.median(l,axis=0).round(3))
