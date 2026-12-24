"""Calibrated landing estimates, metres and seconds, same base frame as x7."""
from pathlib import Path
import numpy as np
import cv2
from projection import CAMS
from x7 import Ballistic as Original
path=Path(__file__).resolve().parent
K=np.array(CAMS[1]['K']);D=np.array(CAMS[1]['D']);R=np.array(CAMS[1]['T'])[:3,:3]
def align(j,u,cal):
    mask=j==1
    if not mask.any():return u
    uv=cv2.projectPoints(u[mask]@R,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    for k in range(2):uv[:,k]-=np.interp(uv[:,1],cal[:,0],cal[:,k+1])
    xy=cv2.undistortPoints(uv.reshape(-1,1,2),K,D).reshape(-1,2)
    v=np.column_stack((xy,np.ones(len(xy))))@R.T
    out=u.copy()
    out[mask]=v/np.linalg.norm(v,axis=1)[:,None]
    return out
def landing(t,j,o,u,drag):
    h=t-t[0]
    M=np.eye(3)-u[:,:,None]*u[:,None,:]
    A=np.concatenate((M,M*h[:,None,None]),2).reshape(-1,6)
    correction=np.zeros_like(o);correction[:,2]=-4.905*h*h
    reg=np.diag([0,0,0,.022,.022,.003])**2
    weights=np.ones(len(t)*3)
    def air(s,v):
        # Integrated first-order quadratic drag along the ballistic path.
        vz=v[2]
        vzs=vz-9.81*s
        return -(abs(vzs)**4*np.sign(vzs)-abs(vz)**4*np.sign(vz)+4*9.81*s*abs(vz)**3)/(12*9.81**2)
    for it in range(5):
        y=(M@(o-correction)[:,:,None]).reshape(-1)
        At=A.T*weights
        x=np.linalg.solve(At@A+reg,At@y)
        e=(A@x-y).reshape(-1,3)
        weights=np.repeat(1/np.sqrt(1+np.sum(e*e,axis=1)/.005**2),3)
        if drag:
            correction[:,2]=-4.905*h*h+drag*air(h,x[3:])
    v=x[3:];eta=(v[2]+np.sqrt(max(0,v[2]**2+19.62*x[2])))/9.81
    if drag and eta>0:
        eta+=drag*air(eta,v)/max(.65,9.81*eta-v[2])
    return x[:2]+v[:2]*eta
def design(plan,raw,start,buf,origin,cal):
    pos,v,stamp,cross,dest,speed=plan
    t,j=buf[:,0],buf[:,1].astype(int)
    o=buf[:,2:5]-origin-[0,0,.02];u=buf[:,5:8]
    uc=align(j,u,cal)
    z=landing(t,j,o,u,0)
    a=landing(t,j,o,uc,0)
    p=landing(t,j,o,uc,.12)
    return np.r_[dest,raw,z,a,p,v[:2],speed,pos[2],stamp-start,(j==0).sum()]
def features(d):
    return np.r_[1,d[:2]/.05,(d[2:4]-d[:2])/.015,(d[4:6]-d[2:4])/.015,
        (d[6:8]-d[4:6])/.015,(d[8:10]-d[6:8])/.005,d[10:12]/.15,
        (d[12]-2.4)/.4,(d[13]-.25)/.08,(d[14]-.3)/.08,(d[15]-4)/4]


class Ballistic(Original):
    """Keep the original flight/state logic and calibrate only the emitted landing XY."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        with np.load(path/'params.npz') as cfg:
            self.W=cfg['W'];self.cal=cfg['cal']
        self.previous=None
        self.output=None
    def push(self,rays,hit):
        plan=super().push(rays,hit)
        if plan is self.previous:return self.output
        self.previous=plan
        self.output=plan
        if plan is None:return None
        pos,v,stamp,cross,dest,speed=plan
        # Full weight around the calibrated forecast horizon; taper outside.
        horizon=cross-stamp
        weight=np.clip(min((horizon-.07)/.065,(.32-horizon)/.08,(stamp-self.start-.09)/.08),0.,1.)
        if weight>0:
            buf=np.array([(t+self.delta[j],j,*o,*u) for t,j,o,u in self.raw_rays if t+self.delta[j]>self.start+.009])
            feat=features(design(plan,self.plan[4],self.start,buf,self.origin,self.cal))
            corrected=dest+weight*(feat@self.W)
            self.output=(pos,v,stamp,cross,corrected,speed)
        return self.output

