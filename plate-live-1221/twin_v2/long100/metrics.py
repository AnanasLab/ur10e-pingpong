from pathlib import Path
import numpy as np,sys
if len(sys.argv)>1: print('ms,tag,active_i,time_s,x_mm,y_mm,z_mm,radial_mm,height_cm')
for p in sorted(Path('.').glob('*.npz')):
 a=np.load(p)
 ms,tag=p.stem.split('-')
 H=a['h']*100; hits=a['hits'][1:]; n=len(H)
 x,y,z=hits[:n,1:4].T*1000
 r=np.hypot(x,y)
 if len(sys.argv)>1:
  for i in range(n):print(ms,tag,i+1,round(hits[i,0],4),*(round(f[i],4) for f in (x,y,z,r,H)),sep=',')
 else:
  print(ms,tag,n,len(hits),round(a['rec'][-1,0],1),'error',float(a['err']),'height',np.round(np.percentile(H,[5,50,95]),1),'radial',np.round(np.percentile(r,[50,95]),1),'z',np.round([z.min(),z.max()],2))
