import numpy as np
def features(t,j,o,u,cross,dest,v,stamp):
    dt=t-cross
    vz=v[2]-9.81*(cross-stamp)
    z=.020+dt*(vz-4.905*dt)
    x,y=dest[:,None]+v[:2,None]*dt
    m=j==0
    z0=o[:,2]+(y-o[:,1])*u[:,2]/np.minimum(-.2,u[:,1])
    ok=m&(abs(z-z0)<.055)
    F=[1,*dest/.05,*v[:2]/.2,(vz+2.5)/.5, (cross-stamp)/.25]
    F.extend([x[0]/.05,y[0]/.05,abs(x[0])/.05,abs(y[0])/.05])
    off=np.stack((x,y,z),axis=1)-o
    err=off-u*(off*u).sum(1)[:,None]
    for k in (0,1,2):
        a=ok if k==0 else j==k
        for b in (a,a&(dt<vz/9.81),a&(dt>=vz/9.81)):
            n=b.sum()
            F.extend([min(n,5)/5])
            if n:
                F.extend(np.clip(err[b]*100,-2,2).mean(0))
            else:F.extend([0.]*3)
    # Estimate velocity and landing using wrist x constrained by lateral y
    wx=o[:,0]+(y-o[:,1])*u[:,0]/np.minimum(-.2,u[:,1])
    dx=np.clip((wx-x)*100,-2,2)
    F.extend([min(4,ok.sum())*.25,np.sum(dx*ok)/max(1,ok.sum()),np.sum(dx*ok*(dt+.4)*6)/max(1,ok.sum())])
    for k in (1,2):
        mask=(j==k)
        count=max(1,mask.sum())
        tau=(dt+.35)*8
        residual=np.clip(err*100,-2.,2.)
        for q in (tau,tau*tau-1,(x/.05),(y/.05)):
            F.extend((residual*(q*mask)[:,None]).sum(0)/count)
    F.extend([x[0]*y[0]/.0025,x[0]**2/.0025,y[0]**2/.0025,v[0]*v[1]/.04,v[0]*y[0]/.01,v[1]*x[0]/.01])
    return np.clip(F,-3.,3.)

from collections import deque
from pathlib import Path
from forecast49 import Ballistic as Arc
COEF=np.load(Path(__file__).with_name('x7_coeff.npy'))

def compatible(rays,delta):
    # Test the wrist ray against contemporaneous fixed views in world space.
    wrist=next((r for r in rays if r[1]==0),None)
    if wrist is None or len(rays)<2:return True
    t,_,o,u=wrist
    for s,k,p,v in rays:
        if not k:continue
        dt=abs(t+delta[0]-s-delta[k])
        if dt>.03:continue
        a,b,c=u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]
        d=p-o
        if abs(a*d[0]+b*d[1]+c*d[2])>(.055+4*dt)*(a*a+b*b+c*c)**.5:
            return False
    return True

def adjust(F,b,h,age,x):
    u=min(1.,max(0.,(h-.18)/.09))
    l,r=b@F
    return (min(.04,max(-.04,l+u*(r-l))) * min(1.,max(0.,(age-.06)/.065))
            * min(1.,max(0.,h/.06))*min(1.,max(0.,(.19-abs(x))/.04)))

class Ballistic(Arc):
    """Keep the original arc for gating and expose calibrated landing X to the policy."""
    def __init__(self,*args):
        super().__init__(*args)
        self.raw_rays=deque()
        self.wrist_rejected=0
        self.calibrated=None
        self.feature=None

    def push(self,rays,hit):
        if not compatible(rays,self.delta):
            self.wrist_rejected+=1
            rays=[r for r in rays if r[1]!=0]
        old=self.plan
        self.raw_rays.extend(rays)
        plan=super().push(rays,hit)
        while len(self.raw_rays)>len(self.buf):self.raw_rays.popleft()
        if plan is None:
            self.calibrated=None
            self.feature=None
            return None
        if plan is old:return self.calibrated
        pos,v,stamp,cross,dest,incoming=plan
        use=[r for r in self.raw_rays if r[0]+self.delta[r[1]]>self.start+.009]
        t,j,o,u=map(np.asarray,zip(*use))
        self.feature=features(t+self.delta[j],j,o-self.origin,u,cross,dest,v,stamp)
        corrected=dest.copy()
        corrected[0]+=adjust(self.feature,COEF,cross-stamp,stamp-self.start,dest[0])
        self.calibrated=(pos,v,stamp,cross,corrected,incoming)
        return self.calibrated

