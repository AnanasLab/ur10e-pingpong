"""RGB-only policy test; save detector stream for isolated hardware interface regressions."""
from env150 import WinterPlate,Detector,Sight
from player150 import Player,forward
from impact150 import touching
import numpy as np,sys,json
from pathlib import Path
out=Path.home()/'sorbonne-sim/plate-live-1221/logs'
w=dict(np.load(out.parent/'actor.npz'))
s=Sight();reader=Detector()
def run(seed):
 e=WinterPlate(seed,s,reader,contact_hz=24000)
 b=e.b
 b.cfg.update(delay=2.2,height=.30)
 try:
  obs=e.reset()
  p=Player(obs['neutral'])
  log=[];heights=[];count=0;z=None;first=None;vpeak=0;speed=0
  for i in range(600):
   obs.update(ref=b.control.x[:6],dref=b.control.v[:6])
   state=p.update(obs)
   goal=None
   if state is not None:
    if first is None:first=obs['t']
    goal=p.goal(forward(state,w)[:6])
   obs=e.step(goal)
   for u in obs['updates']:
    det=np.array([v if v is not None else np.zeros(5) for v in u['boxes']])
    log.append(np.r_[u['available'],u['stamp'],det.ravel()])
   vpeak=max(vpeak,float(np.max(abs(b.v))))
   if len(b.impacts)>count:
    count=len(b.impacts)
    if count>1 and first is not None and b.impacts[-1]-b.impacts[-2]>.17:
     start=b.racket.qpos[2]+.020;z=0.
   if z is not None and not touching(b):
    z=max(z,b.ball.qpos[2]-start)
    if b.ball.qvel[2]<=0:
     heights.append(round(100*z,2));z=None
   if len(heights)>=10 or b.ball.qpos[2]<b.racket.qpos[2]-.078:break
  np.savez(out/f'roll{seed}.npz',packets=np.array(log),neutral=obs['neutral'],first=first,heights=heights)
  print('RGB',seed,first,'camera_frames',3*len(log),'qd',vpeak,'held',b.supported(),'heights cm',heights,flush=True)
 finally:e.close()
try:
 for i in map(int,sys.argv[1:]):run(i)
finally:reader.close();s.close()

