"""Private MuJoCo replay, no hardware imports in the transport."""
import sys,os,numpy as np
from pathlib import Path
src=Path.cwd()
from winter150 import Bench,episode,WIDTH,FACE,Q
from roll150 import Sensor
from impact150 import touching
import json
from multiprocessing import Pool
root=Path.home()/'sorbonne-sim/plate-live-1221'
sys.path.insert(0,str(root))
for key in ('plate','player150','flight','fusion','projection','stroke','tiny'):
 sys.modules.pop(key,None)
from engine import Rally
from plate import attach,SHIFT,ctrl
from real import solve
from backends.stand.jog.motion import feedback
from backends.stand.servo import register
from contextlib import closing
mounts=[json.loads(line) for line in open("mounts150.jsonl")]
class Stream:
 shift=SHIFT
 def __init__(self,s):self.s=s
 def reset(self):self.epoch=0.
 def read(self,t):
  while self.s.pending and self.s.pending[0][0]<=t:
   r,ts,miss,box,T=self.s.pending.pop(0)
   yield r,ts+[.070,.0673,.0805],box
def run(i):
 cfg=episode(944000+i)
 m=mounts[i]
 for k in ('deg','offset_mm'):cfg[k]=m[k]
 cfg.update(delay=2.2,height=.30)
 b=Bench(cfg,contact_hz=24000)
 sensor=Sensor(cfg,np.random.default_rng(i+29112))
 with closing(b):
  b.grip()
  mount=attach(np.asarray(m['goal']),FACE,np.eye(3))
  n=solve(Q,mount)
  pos=register(.04)
  os.chdir(root)
  try:r=Rally(Stream(sensor),n,mount)
  finally:os.chdir(src)
  results=[]
  try:
   r.reset(feedback(b.q,pos))
   start=None;idx=0;z=None;ct=0;peak=0;vmax=0
   for k in range(1450):
    x=feedback(b.q,pos)
    r.t=k*.008
    r.drive(x,b.v,(),deadline=None,publish=lambda *args,**kw:True)
    vmax=max(vmax,np.linalg.norm(r.controller.x[:6]-x[:6]))
    if r.reason and not (r.reason=="серия завершена" and z is not None):break
    if start is None:b.place_ball(0.);b.impacts.clear()
    if r.ready and start is None:start=k
    if start is not None:
     t=(k-start)*.008
     if t<2.2:
      b.place_ball(t);b.ball.qpos[:3]+=SHIFT
     old=b.ball.qpos[:3].copy()
    for _ in b.solver_ticks(r.controller.x[:6]):
     pass
    if start is None:continue
    if t<2.2:
     b.place_ball(t+.008);b.ball.qpos[:3]+=SHIFT
     if t+.008>=2.2:b.ball.qvel[:]=cfg['velocity']+cfg['spin']
    if t+.008>=idx/60:
     sensor.add((t,t+.008),old,b.ball.qpos[:3],b.q,b.ball.qvel[:3]);idx+=1
    peak=max(peak,np.linalg.norm(ctrl.jac(ctrl.poses(x))[:3]@b.v))
    if len(b.impacts)>ct:
     ct=len(b.impacts)
     if ct>1 and b.impacts[-1]-b.impacts[-2]>.17:
      floor=b.racket.qpos[2]+.020;z=0.
    if z is not None and not touching(b):
     z=max(z,b.ball.qpos[2]-floor)
     if b.ball.qvel[2]<=0:
      results.append(round(float(z)*100,1));z=None
      if len(results)==10:break
    if b.ball.qpos[2]<b.racket.qpos[2]-.078:break
  except Exception as e:r.reason=repr(e)
  finally:r.close()
  return dict(seed=i,err=round(vmax,4),n=len(results),h=results,msg=r.reason,peak=round(float(peak),3),held=bool(b.supported()),calls=r.calls)
if __name__=='__main__':
 with Pool(5) as pool,open(root/'logs/closed.jsonl','w') as f:
  for row in pool.imap(run, range(20)): print(json.dumps(row),file=f,flush=True)

