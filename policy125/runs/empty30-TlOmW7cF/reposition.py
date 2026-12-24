from compare_inertia import *
from validate import preflight
from scipy.spatial.transform import Rotation
ref=fk(Q,3)['tool0'][0,:3,:3]
def run(base,tr,pose_penalty):
 def parts(x):
  return x[:6], np.r_[0,0,x[6:10]]
 def err(x):
  q,v=parts(x)
  a=fk(q,3)['tool0'][0,:3,:3]@ref.T
  return np.r_[a[:2,2],(pt(q+v*.00001)[0]-pt(q-v*.00001)[0])/.00002-[0,0,speed]]
 def loss(x):
  q,v=parts(x)
  delta=pt(q)[0]-pt(Q)[0]
  return (delta@delta)+pose_penalty*np.sum((q-base)**2)+1e-4*(v@v)
 x0=np.r_[base,[-.22,-.32,0,0]]
 bnds=list(zip(base-1.42,base+1.42))+[(-2.95*tr,2.95*tr)]*4
 sol=minimize(loss,x0,method='SLSQP',bounds=bnds,constraints=dict(type='eq',fun=err),tol=1e-9,options=dict(maxiter=120))
 q,v=parts(sol.x)
 print('best',sol.success,'q',np.rad2deg(q),'v',v,'tip',pt(q),'error',err(sol.x))
 if not sol.success:return
 moves=plan(v,tr)
 for m in moves:m.to+=q-Q
 try:print(preflight(q,moves,3,controller(),.4))
 except ValueError as ex:print(ex);return
 np.savez('newzero_%d_%d.npz'%(int(np.rad2deg(base[3])),round(tr*1.e3)),q=q,v=v)
if __name__=='__main__':
 for base in [Q,np.load('ur09/108.npy')[0,1:7]]:
  for tr in [.108,.12]:run(base,tr,.004)
