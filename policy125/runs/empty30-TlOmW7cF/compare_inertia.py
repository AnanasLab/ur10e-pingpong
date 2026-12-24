from validate import empty,audit
from geometry import pt,Q,TCP,HIT
from motion import Move,swings,trace,direction,HALF,RAMP,J,speed,controller
from scipy.optimize import minimize
import numpy as np,mujoco as mj
from sorbonne.model import fk
np.set_printoptions(precision=5,suppress=True)
model=empty(3)
d=mj.MjData(model)
d.qpos[:]=Q
mj.mj_forward(model,d)
def prod(v):
    x=np.zeros(6);mj.mj_mulM(model,d,x,np.array(v,dtype=float));return x
M=np.array([prod(v) for v in np.eye(6)])
def plan(v,tr=RAMP):
 s=max(abs(v));offset=v*(HALF-tr)/2
 return [Move(Q-offset,.65,.1)]+[Move(Q+(-1)**i*offset,s/tr,s) for i in range(7)]+[Move(Q,.65,.1)]
def cases(v,tr=RAMP):
 q=trace(Q,plan(v,tr));vel=np.gradient(q,.002,axis=0);a=np.gradient(vel,.002,axis=0)
 return q,vel,a
def analyse(name,q,v,a):
 global controller
 x=pt(q);start=pt(Q)[0]
 y=pt(q,TCP)
 rt=fk(q,3)['tool0'][:,:3,:3]
 dz=1.e5*(pt(q+v*.000005)-pt(q-v*.000005))
 vel=dz[np.where((x[:-1,2]<start[2])&(x[1:,2]>=start[2])&(dz[:-1,2]>.2))[0]]
 tau=[];acc=[];ek=[];grav=[]
 for qi,vi,ai in zip(q,v,a):
  d.qpos[:]=qi;d.qvel[:]=vi;d.qacc[:]=ai;mj.mj_inverse(model,d)
  acc.append(prod(ai));ek.append(vi@prod(vi)*.5)
  tau.append(d.qfrc_inverse.copy())
  d.qvel[:]=0;mj.mj_forward(model,d);grav.append(d.qfrc_bias.copy())
 print(name,'peak v joint',np.abs(v).max(0).round(4),'qdd',np.max(abs(a)).round(4),'hit',vel[0].round(5),'span mm',(np.ptp(x,axis=0)*1.e3).round(2),'peak tilt deg',np.rad2deg(np.arccos(np.clip(-rt[:,2,1],-1,1))).max().round(3))
 print('tau',np.abs(tau).max(0).round(2),'at rest',np.abs(grav).max(0).round(2),'M*a',np.abs(acc).max(0).round(3),'Ek',round(max(ek),4),'TCP',np.max(np.linalg.norm(np.diff(y,axis=0),axis=1))/.002)
def optimize(which,amax=3,tr=RAMP,xy=0):
 ix=np.array(which)-1
 def expand(x):
  v=np.zeros(6);v[ix]=x;return v
 def loss(x):
  v=expand(x);return v@M@v
 def eq(x):return (J@expand(x)-[0,0,speed])[0 if (1 in which or 5 in which) else 1:] if not xy else (J@expand(x))[2:]-speed
 cons=[dict(type='eq',fun=eq)]
 if xy:cons.append(dict(type='ineq',fun=lambda x: xy**2-np.sum((J@expand(x))[:2]**2)))
 opt=minimize(loss,direction[ix],bounds=[(-amax*tr,amax*tr)]*len(ix),constraints=cons,method='SLSQP',tol=1e-12)
 if not opt.success:
  print(which,'fail',opt.message);return
 v=expand(opt.x)
 print('cmd',which,v.round(4))
 analyse(str(which),*cases(v,tr))
 return v
if __name__=='__main__':
 print('inertia matrix',M,'J',J)
 r=np.load('ur07/4/series.npy')
 analyse('ur07',r[:,1:7],r[:,7:13],np.gradient(r[:,7:13],r[:,0],axis=0))
 for which in ([2,3,4],[1,2,3,4,5],[2,3,4,5],[1,2,3,4,5,6]):optimize(which)
 for xy in (.01,.03,.05):optimize([1,2,3,4,5],xy=xy)
 for xy in (0,.01,.03):optimize([1,2,3,4,5],2,HALF/2,xy)
