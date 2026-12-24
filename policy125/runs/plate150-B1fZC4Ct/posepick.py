import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sorbonne_control import control as c
from sorbonne.model import fk
G=c.Controller().guard
R=np.array([[-1,0,0],[0,0,-1],[0,-1,0]])
def find(t):
 def err(q):
    f=c.poses(c.target(q,.04))['tool0']
    return np.r_[f[:3,3]-t,Rotation.from_matrix(f[:3,:3].T@R).as_rotvec()]
 seeds=[[1.44,.9,-2.16,1.3,1.44,3.15],[1.44,-1.2,2.18,2.14,-1.44,.03],[1.44,-1.2,2.18,2.14,4.58,.03],[-1.42,-2.2,-2.21,1.25,1.52,3.1],[-1.42,-4.,2.,1.95,-1.3,3.16]]
 for a in seeds:
    res=least_squares(err,a,bounds=(c.MIN[:6],c.MAX[:6]),max_nfev=70,gtol=1.e-10)
    if np.linalg.norm(res.fun)<.0001:
        x=c.target(res.x,.04)
        print(np.round(t,4),np.round(res.x,5),G.path(x,x))
        if not G.path(x,x):
            np.save('qwin.npy',res.x);return True
if __name__=='__main__':
 for y in [-.764,-.72,-.83,-.65]:
    if find([.101742,y,.132]):break
