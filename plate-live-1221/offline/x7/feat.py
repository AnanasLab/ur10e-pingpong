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

