from drive import Q,P,ctrl,tool,mj
from pose_select import LOW,HIGH
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from types import SimpleNamespace
import numpy as np
def ik(p,angle=0):
    R=Rotation.from_euler('z',angle,degrees=True).as_matrix()@np.array([[-1.,0.,0.],[0.,0.,-1.],[0.,-1.,0.]])
    def err(q):
        frames=ctrl.poses(ctrl.target(q,.0285))
        return np.r_[tool(SimpleNamespace(frames=frames))-p,Rotation.from_matrix(frames['tool0'][:3,:3]@R.T).as_rotvec()]
    q=least_squares(err,LOW[0],gtol=1e-12,ftol=1.e-12).x
    assert max(abs(err(q)))<1e-5,(q,err(q))
    return q
if __name__=='__main__':
    from sorbonne.proximity import StandProbe
    guard=ctrl.Guard()
    probe=StandProbe()
    for z in [.12,.14,.16,.18,.20,.22,.24]:
        for y in [-.8,-.9,-.98,-1.03,-1.12]:
            p=np.array([0.,y,z]);q=ik(p);x=ctrl.target(q,.0285)
            nearest=probe.query(ctrl.poses(x),.25)
            n=next((v for v in nearest if v['part'].startswith(('guard','Clear','Printed'))),None)
            print(p,q.round(2),guard.path(x,x) or 'ok', '' if n is None else (n['link'],n['part'],round(1000*n['separation'])))
    guard.close()
