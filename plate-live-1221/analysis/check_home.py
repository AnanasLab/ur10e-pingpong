import numpy as np
from pathlib import Path
from real import Rally,attach,SHIFT,feedback
from backends.stand.servo import register
from contextlib import closing
class Source:
 shift=SHIFT
 def reset(self):raise AssertionError('policy armed')
for path in sorted(Path('logs').glob('real-*/rally.npz')):
 a=np.load(path)
 if not len(a['points']):continue
 mount=attach(**dict(np.load(path.parent/'mount.npz')))
 x=feedback(a['steps'][-1,3:9],register(.0391))
 with closing(Rally(Source(),a['neutral'],mount,home_only=True)) as r:
  r.reset(x)
  for k in range(500):
   if r.control(None,k*.008) is None:break
   r.drive(x,r.controller.v[:6],(),deadline=None,publish=lambda *args,**kw:True)
   x=r.controller.x.copy()
  print(path.parent.name,k,r.reason,r.calls)
  assert r.calls==0 and r.reason=='возврат в home' and np.allclose(x[:6],r.neutral)

