from task import *
def inverse_approach(obs,vel):
    speed=np.max(abs(vel));n=max(1,int(np.ceil(speed/(2*DT))))
    distance=n*DT*(speed-(n-1)*DT)
    return obs['q']+vel*(distance/max(1e-13,speed))
def jac(c):
    J=ctrl.jac(c.frames).copy()
    J[:3]+=np.cross(J[3:].T,tool(c)-c.frames['tcp'][:3,3]).T
    return J
