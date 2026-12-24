import sys,time
sys.path.insert(0,'vision49_live')
import engine,x7
from types import SimpleNamespace
import numpy as np
from pathlib import Path
from collections import deque
from plate import Q,WIDTH,SHIFT,FACE,ctrl
jaw=ctrl.target(Q,WIDTH)[6]
exec(open('offline/gap7/strict.py').read().split('class Feed:')[1].split('def replay')[0].join(['class Feed:','']))
root=Path(__file__).parent
for f in sorted((root/'data').glob('real*.npz'),reverse=True):
 d=Path('logs')/f.stem
 a=np.load(d/'rally.npz');s=a['steps'];fc=a['forecasts']
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=float((d/'epoch.txt').read_text());rows=rows[rows[:,0]>=0]
 times=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0])
 r=engine.Rally.__new__(engine.Rally)
 r.source=Feed();r.source.i=0;r.epoch=0.;r.side=engine.SideDetections();r.history=deque(maxlen=80);r.points=[];r.first=None
 r.track=engine.Tracker();r.player=SimpleNamespace()
 r.filter=x7.Ballistic(engine.BASE_LAG-np.array(engine.CAL['relative_lag_s']),FACE+SHIFT)
 nxt=0;z=[];lat=[]
 for k,tm in enumerate(times):
  if tm<0:continue
  x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
  if tm<nxt-1e-6:continue
  nxt=max(nxt+1/60,tm+.001)
  t0=time.perf_counter();r.vision(x,tm);lat.append((time.perf_counter()-t0)*1000)
  if r.filter.plan is not None:
   pos,v,stamp,cross,dest,incoming=r.filter.plan
   z.append([tm,r.filter.start,stamp,cross,*dest,*v,r.player.plan[4][0],r.filter.flight,*r.filter.feature])
 z=np.asarray(z)
 print(f.stem,len(z),r.filter.wrist_rejected,np.percentile(lat,[50,99]).round(2),flush=True)
 np.savez(root/'res'/f.name,z=z,lat=lat)
