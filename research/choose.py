import numpy as np
from fusion import ray,OFF
from projection import project
def select(p,right,dt):
    # p sorted by descending confidence in original crop pixels
    x,y,w,h,c=p.T
    valid=(w>12)&(w<30)&(h>12)&(h<35)&(x>60)&(x<255)&(y<235)&(abs(w-h)<10)
    if right[4]>=.45 and 9<right[2]<29 and abs(dt)<.02:
        o,u=ray(2,right[:2]-.5+OFF[2])
        pts=project(o+((np.array([-.10,.30])-o[0])/u[0])[:,None]*u,1)-OFF[1]+.5
        a,b=pts
        d=b-a
        rel=p[:,:2]-a
        err=np.linalg.norm(rel-np.clip(rel@d/(d@d),0,1)[:,None]*d,axis=1)
        valid &= (c>=.25)|((err<7+1000*abs(dt))&(c>=.02))
    else:valid &= c>=.25
    if not valid.any():return np.zeros(5)
    return p[valid.argmax()].copy()

