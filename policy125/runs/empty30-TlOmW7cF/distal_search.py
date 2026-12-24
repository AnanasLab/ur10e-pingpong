from compare_inertia import *
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from validate import preflight
def ik_yaw(q,phi):
 t=fk(Q,3)['tool0'][0]
 tgt=t.copy();tgt[:3,:3]=Rotation.from_rotvec([0,0,phi]).as_matrix()@t[:3,:3]
 tgt[:3,3]=pt(Q)[0]-tgt[:3,:3]@HIT
 return least_squares(lambda x:(fk(x,3)['tool0'][0]-tgt)[:3].ravel(),q,gtol=1.e-10)
def search():
 for x in (Q,np.load('ur09/108.npy')[0,1:7]):
  for sign in (-1,1):
   q=x.copy(); sols=[]
   for deg in np.arange(0,141,2)*sign:
    opt=ik_yaw(q,np.deg2rad(deg))
    if opt.cost>1e-10:break
    q=opt.x
    jac=(pt(q+np.eye(6)*1e-6)-pt(q)).T*1e6
    def loss(a):return sum((jac[:2,2:]@a)**2)+1e-7*sum(a*a)
    result=minimize(loss,np.zeros(4),bounds=[(-.324,.324)]*4,constraints=dict(type='eq',fun=lambda a:jac[2,2:]@a-speed),method='SLSQP',tol=1e-11)
    if result.success:
     v=np.r_[0,0,result.x];sols.append((loss(result.x)**.5,deg,q,v,jac@v))
   if not sols:continue
   for best in [sols[0],min(sols,key=lambda a:a[0])]:
    print('best',best[0:2],np.degrees(best[2]),best[3:])
    v=best[3];q=best[2];moves=plan(v)
    for m in moves:m.to+=q-Q
    try:print(preflight(q,moves,3,controller(),.4))
    except ValueError as ex:print(ex)
if __name__=='__main__':search()
