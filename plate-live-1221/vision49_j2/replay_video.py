import real,engine,time
import numpy as np
from pathlib import Path
from contextlib import closing
from plate import SHIFT,attach,ctrl,WIDTH
d=Path('logs/real-1797968274011770972')
data=np.load(d/'rally.npz')
q=data['neutral'];mount=attach(**dict(np.load(d/'mount.npz')))
serve=real.compensated_pose(q,mount,.4)
delta=real.compensated_pose(q,mount,.8)-q
b=np.load('vision49_j2/check_boxes.npy')
ep=float((d/'epoch.txt').read_text())
b[:,:4]-=ep;b[:,0]+=.00223
print(b[0,:4],b[-1,:4],max(np.diff(b[:,0])))
b[:,:4]-=b[0,0]-.04
class Source:
 shift=SHIFT
 def reset(self):
  self.i=0;self.epoch=0.
 def read(self,t):
  while self.i<len(b) and b[self.i,0]<=t:
   r=b[self.i];self.i+=1
   yield r[0],r[1:4],r[4:].reshape(3,5)
with closing(engine.Rally(Source(),q,mount,serve_q=serve,delta_q=delta)) as a:
 x=ctrl.target(serve,WIDTH)
 a.reset(x)
 ts=[];cmd=[];diff=[]
 w,damp,lag=17.033-.223*10/45,.693+.389*10/45,.145-.382*10/45
 hist=[x[:6].copy()]*3;dq=np.zeros(6)
 for i in range(int((b[-1,0]+1.2)/.008)):
  a.t=.008*i

  t=time.perf_counter()
  a.drive(x,dq,(),deadline=None,publish=lambda *args,**kwargs:True)
  if a.calls:
   ts.append((time.perf_counter()-t)*1000)
   cmd.append(a.controller.v[:6])
   diff.append(np.max(np.abs(a.controller.x[:6]-a.prior)))
  hist.append(a.controller.x[:6].copy())
  for j in range(4):
   age=1+lag-.25*j
   target=hist[-1-int(age)]*(1-age%1)+hist[-2-int(age)]*(age%1)
   dq+=.002*(w*w*(target-x[:6])-2*damp*w*dq)
   x[:6]+=.002*dq
  if a.reason:break
 print(a.leads,a.speedcaps,'calls',a.calls,'flights',a.player.flight,'reason',a.reason,'limited',a.limited,'samples',len(cmd),'updates',a.filter.updates)
 if cmd:
  print('ref deviation deg',np.degrees(np.percentile(diff,[50,95,100])),'ms',np.percentile(ts,[50,95,100]),'peak acceleration',abs(np.diff(cmd,axis=0)).max(0)/.008)
 assert a.calls and np.isfinite(cmd).all()
