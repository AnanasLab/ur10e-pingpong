exec(open("twin_v2/legacy_fit.py").read().split("rows=[]")[0])
from real import locate,Rally,feedback
from backends.stand.servo import register
from contextlib import closing
from unittest.mock import patch
from align import tilt,OFF
import time,tempfile
class Source:
 shift=SHIFT
 alignment_only=True
 maps=None
for d in ds:
 read(d);get()
 frames=[vid(d,name,np.linspace(.15,1.3,9),None) for name in ['wrist','left','right']]
 def images():
  ims=next(batch)
  return np.ones(3)*time.monotonic(),[im[:k,u:u+k,::-1] for im,k,(u,_) in zip(ims,[240,320,320],OFF)]
 batch=iter(zip(*frames))
 qi=qt(.5)
 with tempfile.TemporaryDirectory(dir='offline') as tmp,patch('real.sample',lambda maps:images()):
  neutral,mount=locate(Source(),qi,Path(tmp))
 x=feedback(qi,register(.0391))
 with closing(Rally(Source(),neutral,mount,home_only=True)) as r:
  r.reset(x)
  for k in range(500):
   if r.control(None,k*.008) is None:break
   r.drive(x,r.controller.v[:6],(),deadline=None,publish=lambda *args,**kw:True)
   x=r.controller.x.copy()
  print(tag,r.reason,round(tilt(ctrl.poses(x)['tool0'][:3,:3]@mount[1]),3))
  assert r.reason=='возврат в home'

