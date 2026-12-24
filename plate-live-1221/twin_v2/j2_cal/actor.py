import sys,json,traceback
sys.path.insert(0,'vision49_j2')
from pipe49 import *
from virtual import Ballistic,align
import engine
engine.Ballistic=Ballistic
from real import feedback,Rally,compensated_pose,ctrl,WIDTH,SHIFT
from collections import deque
from contextlib import closing
class Feed:
 shift=SHIFT
 def __init__(self):self.queue=deque()
 def reset(self):self.epoch=0.
 def read(self,t):
  while self.queue and self.queue[0][0]<=t:yield self.queue.popleft()
work=Path('twin_v2/j2_cal')
cases=json.load(open(work.parent/'grip49/poses.json'))
def run(f,c):
 while True:
  name,info=list(cases.items())[int(read(f,1)[0])]
  q,off,B=[np.array(info[k]) for k in ('q','off','B')]
  mount=off,B
  serveq=compensated_pose(q,mount,.4)
  delta=compensated_pose(q,mount,.8)-q
  src=Feed()
  with closing(Rally(src,q,mount,serve_q=serveq,delta_q=delta)) as a:
   x=feedback(serveq,round(info["pre"]));a.reset(x)
   c.sendall(serveq.tobytes())
   reason=''
   while True:
    u=read(f,13)
    if u[0]==-1:break
    if u[0]==-2:
     r=read(f,19)
     src.queue.append((r[0],r[1:4],align(r[4:].reshape(3,5))))
     continue
    a.t=1.2+u[0];x[:6]=u[1:7]
    try:
     goal=a.drive(x,u[7:],(),deadline=None,publish=lambda *args,**kw:True)
     reason=a.reason
    except RuntimeError as e:
     reason=str(e);goal=x[:6];traceback.print_exc()
    c.sendall(np.r_[goal,a.calls,a.player.flight,float(bool(reason))].astype('d').tobytes())
    if reason:break
   print(name,reason,a.calls,a.player.flight,flush=True)
   (work/(name+'.json')).write_text(json.dumps(dict(reason=reason,calls=a.calls,flights=a.player.flight,limits=a.limited,lead=a.leads,speed=a.speedcaps,updates=a.filter.updates),ensure_ascii=False))
   np.savez(work/(name+'_actor.npz'),steps=a.log,forecasts=a.forecasts,points=a.points)
serve('actor',run)
