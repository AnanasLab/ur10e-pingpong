from compare_inertia import *
from validate import preflight
from wrist_load import sample,Z
def get_v(q,tr=.12,amax=2.95):
 j=(pt(q+np.eye(6)*1e-6)-pt(q)).T*1e6
 v=np.zeros(6);v[3]=-amax*tr;v[1:3]=np.linalg.solve(j[1:,1:3],[0,speed]-j[1:,3]*v[3]);v[4]=-(j@v)[0]/j[0,4]
 v[1:3]=np.linalg.solve(j[1:,1:3],[0,speed]-(j[:,3:]@v[3:])[1:])
 return v
