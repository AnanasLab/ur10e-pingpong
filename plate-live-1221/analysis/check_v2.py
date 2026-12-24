exec(open("twin_v2/legacy_fit.py").read().split("rows=[]")[0])
from engine import Rally
from contextlib import closing
class Source:
 shift=SHIFT
 def reset(self):
  self.epoch=0.;self.i=0
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   r=rows[self.i];self.i+=1
   yield r[0],r[1:4],r[4:].reshape(3,5)
for d in ds:
 read(d);get()
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=epoch
 src=Source();src.reset()
 with closing(Rally(src,a['neutral'],(off,B))) as r:
  r.epoch=r.armed=r.lastpacket=0.;r.controller.reset(np.r_[a['neutral'],jaw])
  next_t=0.
  for k,tm in enumerate(t):
   if tm<0:continue
   x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
   if tm<next_t-.000001:continue
   next_t+=1/60;r.t=tm
   r.controller.x[:6]=s[k-1,15:21]
   r.controller.v[:6]=(s[k-1,15:21]-s[k-2,15:21])/.008
   r.decide(x,s[k,9:15])
   if r.reason:break
  print(tag,r.calls,r.player.flight,r.reason,r.wall_rejections, r.first)
  if tag=='6233':assert not r.calls
  elif len(fc):assert r.calls

