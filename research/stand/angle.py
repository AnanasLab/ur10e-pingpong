"""Estimate angular size from the measured silhouette without assuming contact."""
import numpy as np
from fit import root, points, unit, c0, Tracker, tip, R
def estimate(frames):
    t=Tracker(c0)
    out=[]
    zero=(tip-c0[:3,3])+R[2]*105.
    for im in frames:
        U=unit(points(t,im),True)
        # Rays on the sphere boundary intersect a plane on the unit sphere.
        # IRLS directly in ray space, without using the radius or the tip in the fit.
        p=zero/np.linalg.norm(zero)
        c0cos=np.sqrt(1.-(105./np.linalg.norm(zero))**2)
        for h in [0.010,0.008,0.006,0.004,0.003]+[0.0015]*12:
            w=1/(1+((U@p-c0cos)/h)**2)
            center=np.average(U,axis=0,weights=w)
            dif=U-center
            p=np.linalg.eigh((dif.T*w)@dif)[1][:,0]
            p=p*np.sign(p@center)
            c0cos=p@center
        sin=np.sqrt(1.-c0cos**2)
        b=p*(105./sin)
        off=b-(tip-c0[:3,3])
        out.append([np.degrees(np.arccos(c0cos)),np.linalg.norm(off),np.sum(np.abs(U@p-c0cos)<.0015)])
    return np.array(out)
if __name__=='__main__':
    data=estimate(np.load(root/'held-frames.npy',mmap_mode='r'))
    print('nominal half angle, deg',np.degrees(np.arcsin(105./np.linalg.norm(tip-c0[:3,3]+R[2]*105.))))
    print('p05 median p95',np.round(np.percentile(data,[5,50,95],axis=0),3))
    np.savetxt(root/'apparent.csv',data,delimiter=',',header='angle_deg,tip_distance_if_105_mm,ray_inliers',comments='',fmt='%.6f')
