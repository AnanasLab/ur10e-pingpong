from backends.stand.servo import register
from real import *
from plate import arm_profile
from engine import Rally
from types import SimpleNamespace
import before_front as old
data=[Path('logs/real-'+str(i)+'/mount.npz') for i in [1797884160814244114,1797884260474258749,1797884327820059667]]
for f in data:
 d=np.load(f);q,x,R=[d[k] for k in ('q','x','R')]; m=attach(q,x,R);n=solve(Q,m)
 y=feedback(q,register(.0391))
 src=SimpleNamespace(reset=lambda:None,read=lambda _:[],epoch=time.monotonic())
 with closing(old.rally_controller(m)) as a,closing(Rally(src,n,m)) as run:
  g=run.controller.guard
  assert set(a.guard.names)-set(g.names)=={'limit_front__0'} and len(g.names)==len(a.guard.names)-1
  assert np.array_equal(a.guard.pairs-1,g.pairs)
  print(f,a.guard.path(y,y),'->',repr(g.path(y,y)))
  run.reset(y);gaps=[]
  for i in range(500):
   run.t=i*.008
   gaps.append(g.inspect(y,.2))
   run.drive(y,run.controller.v[:6],(),deadline=None,publish=lambda *a,**kw:True)
   y=run.controller.x.copy()
   if run.ready:break
  print('ready',run.ready,run.t,'mm',1000*np.min(gaps,axis=0))
  assert run.ready and not run.reason
with closing(ctrl.Guard()) as a,closing(arm_profile().Guard()) as b:
 assert set(a.names)-set(b.names)=={'limit_front__0'}
