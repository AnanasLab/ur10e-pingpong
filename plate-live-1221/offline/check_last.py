from real import *
from engine import Rally
from contextlib import closing
from backends.stand.jog.motion import feedback
from backends.stand.servo import register
for f in sorted(Path('logs').glob('real-*/mount.npz'))[-3:]:
 d=np.load(f);q,x,R=[d[k] for k in ('q','x','R')]; m=attach(q,x,R);n=solve(Q,m)
 print(f,x,tilt(R),np.degrees(n).round(2),np.load(f.parent/'rally.npz')['steps'].shape)
 with closing(Rally(None,n,m)) as a:
  y=feedback(q,register(.0391));g=a.controller.guard
  print('initial',g.path(y,y),'dest',g.path(y,feedback(n,register(.0391))))
  try:a.reset(y)
  except Exception as e:print(e)
