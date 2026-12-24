from compare_inertia import *
from validate import preflight
from wrist_load import sample,Z
def get_v(q,tr=.12,amax=2.95):
 j=(pt(q+np.eye(6)*1e-6)-pt(q)).T*1e6
 v=np.zeros(6);v[3]=-amax*tr;v[1:3]=np.linalg.solve(j[1:,1:3],[0,speed]-j[1:,3]*v[3]);v[4]=-(j@v)[0]/j[0,4]
 v[1:3]=np.linalg.solve(j[1:,1:3],[0,speed]-(j[:,3:]@v[3:])[1:])
 return v
for base in [Q,np.load('ur09/108.npy')[0,1:7]]:
 for tr in [.108,.12]:
  v=get_v(base,tr)
  moves=plan(v,tr)
  for m in moves:m.to+=base-Q
  try:print(preflight(base,moves,3,controller(),.4))
  except ValueError as ex:print(ex);continue
  q=trace(base,moves)
  vel=np.gradient(q,.002,axis=0);a=np.gradient(vel,.002,axis=0)
  analyse('partial',q,vel,a)
  t=np.array([sample(*row) for row in zip(q,vel,a)])
  diff=t-sample(base,Z,Z)
  print('v',v,'dF',np.linalg.norm(diff[:,9:12],axis=1).max(),'dM',np.linalg.norm(diff[:,6:9],axis=1).max(),'dTau',abs(diff[:,:4]).max(0))
