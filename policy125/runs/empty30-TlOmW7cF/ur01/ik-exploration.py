from geometry import *
from scipy.optimize import least_squares
g=Planner()
from sorbonne.model import Q0
print("Q0",np.degrees(Q0),g.g.path(feedback(Q0,2),feedback(Q0,2)))
T=c.poses(feedback(Q,2))['tool0']
def fun(q):return (c.poses(feedback(q,2))['tool0']-T)[:3,:].ravel()
for a in [Q,Q+[0,0,0,np.pi,-2*Q[4],np.pi],Q+[0,2,-4,1,0,2*np.pi], Q+[0,2,-4,1,0,2*np.pi]]:
    res=least_squares(fun,a)
    b=res.x
    b[5]%=2*np.pi
    x=feedback(b,2);z=g.measure(x)
    print(round(np.linalg.norm(fun(b)),6),np.degrees(b).round(2),g.g.path(x,x),g.g.path(feedback(Q0,2),x),z["stand"]["mm"],z['own']['mm'])
    print(np.round((pt(b+np.eye(6)*1e-6)-pt(b)).T*1e6,3))
