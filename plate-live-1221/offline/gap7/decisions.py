import sys
sys.path.insert(0,'vision49_live')
exec(open('analysis/contact_fit.py').read().split('rows=[]')[0])
from engine import Rally
import candidate,engine;engine.Ballistic=candidate.Ballistic
from contextlib import closing
class Source:
 shift=SHIFT
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   r=rows[self.i];self.i+=1
   yield r[0],r[1:4],r[4:].reshape(3,5)
for d in sorted(Path('logs').glob('real-179796*')):
 if d.name[11:15] not in ['4889','4962','6039','6431']:continue
 read(d);get()
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=epoch
 src=Source();src.i=0
 with closing(Rally(src,a['neutral'],(off,B),serve_q=a['serve_q'],delta_q=a['active_delta_q'])) as r:
  r.epoch=r.armed=r.lastpacket=0.
  next_t=0.; goals=[]
  for k,tm in enumerate(t):
   if tm<0:continue
   x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
   if tm<next_t-.000001:continue
   next_t=max(next_t+1/60,tm+.001)
   r.controller.x=np.r_[s[max(0,k-1),15:21],jaw]
   r.controller.v=np.r_[(s[max(0,k-1),15:21]-s[max(0,k-2),15:21])/.008,0.]
   r.t=tm
   r.decide(x,vs(tm))
   if r.reason:break
   if r.calls:goals.append([tm,*r.goal])
  z=np.asarray(r.forecasts)
  print(tag,r.reason,r.calls,r.player.flight,r.filter.recovered,'max x',abs(z[:,4]).max(),'last',z[-1,0])
  assert np.isfinite(goals).all()
  np.savez('offline/gap7/'+tag+'-policy.npz',forecasts=z,goals=goals)
