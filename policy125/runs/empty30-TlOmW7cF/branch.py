from compare_inertia import *
from scipy.optimize import least_squares
from geometry import here
from validate import preflight
def ik(q,base=Q):
 from sorbonne.model import fk
 ref=fk(base,3)['tool0'][0]
 return least_squares(lambda x:(fk(x,3)['tool0'][0]-ref)[:3].ravel(),q,gtol=1.e-12).x
b=ik(Q+[0,0,0,np.pi,-2*Q[4],np.pi]); b[5]%=2*np.pi
d.qpos[:]=b;mj.mj_forward(model,d);Mb=np.array([prod(v) for v in np.eye(6)])
Jb=(pt(b+np.eye(6)*1e-6)-pt(b)).T*1e6
print('b',b,np.degrees(b)); print(Jb)
for n in [3,4,5]:
 for tr in [.108,.120]:
  ix=np.array({3:[1,2,3],4:[1,2,3,4],5:[0,1,2,3,4]}[n])
  def full(x):
   v=np.zeros(6);v[ix]=x;return v
  def loss(x):
   v=full(x);return v@Mb@v
  def eq(x):
   return (Jb@full(x)-[0,0,speed])[1 if n==3 else 0:]
  opt=minimize(loss,np.zeros(n),bounds=[(-2*tr,2*tr)]*n,constraints=dict(type='eq',fun=eq),method='SLSQP',tol=1e-12)
  if not opt.success:print(n,tr,opt.message);continue
  v=full(opt.x)
  moves=plan(v,tr)
  for m in moves:m.to=b+(m.to-Q)
  q=trace(b,moves)
  vel=np.gradient(q,.002,axis=0);a=np.gradient(vel,.002,axis=0)
  print('sol',n,tr,v)
  analyse('ik',q,vel,a)
  np.savez('branch%d-%d.npz'%(n,round(tr*1000)),q=q,v=vel,a=a)
