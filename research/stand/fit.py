"""Re-evaluate the exact stationary samples. No connection to the robot or camera."""
from pathlib import Path
import numpy as np
from detect import Tracker, c0, R, K, tip, cv
from scipy.ndimage import map_coordinates
root = Path(__file__).parent
rays = np.load(root/'rays.npy')
alpha=np.radians(70)
basis = np.array([[np.cos(alpha),np.sin(alpha)],[-np.sin(alpha),np.cos(alpha)]])
def points(T,im):
    # Identical samples to the baseline contour tracker.
    s=cv.remap(im,T.xmap,T.ymap,cv.INTER_LINEAR).astype('float32')
    g=s[:,4:]-s[:,:-4];energy=np.sqrt(np.sum(g*g,axis=2))
    energy[~(T.good[:,4:]&T.good[:,:-4])]=0.
    ix=energy.argmax(axis=1)
    good=(ix>=2)&(ix<energy.shape[1]-2)&(energy.max(1)>20.)
    jj=ix[good]
    rg=jj[:,None]+np.arange(-2,3)[None,:]
    ew=energy[np.flatnonzero(good)[:,None],rg]
    shift=np.sum(ew*T.offset[rg+2],axis=1)/np.sum(ew,axis=1)
    return T.u[good]+shift[:,None]*T.n[good]
def unit(pts,correct):
    if correct:
        a=np.array([map_coordinates(f,pts[:,::-1].T,order=1) for f in rays.transpose(2,0,1)]).T@c0[:3,:3].T
    else:
        a=np.column_stack([pts,np.ones(len(pts))])@np.linalg.inv(K).T@c0[:3,:3].T
    return a/np.linalg.norm(a,axis=1)[:,None]
def fit(u,r=105.,vary=False):
    a=np.array([0.,0.,r])
    for width in (6.,3.,1.5,.9,.7,.7,.7,.7)+((.7,)*12 if vary else ()):
        x,y,r=a
        z=np.sqrt(max(1.,r*r-x*x-y*y))
        b=tip-c0[:3,3]+np.array([x,y,z])@R
        v=b-(u@b)[:,None]*u
        dist=np.linalg.norm(v,axis=1)
        err=dist-r
        J=(v/dist[:,None])@(R[:2]-a[:2,None]/z*R[2]).T
        if vary:J=np.c_[J,(v/dist[:,None])@R[2]*r/z-1]
        w=1/(1+(err/width)**2)
        d=J.shape[1]
        a[:d]-=np.linalg.solve((J.T*w)@J+1.e-5*np.eye(d),(J.T*w)@err)
    return np.r_[a[:2]@basis,a[2],sum(abs(err)<1.5),np.median(abs(err))]
def analyze(frames):
    t=Tracker(c0)
    recorded=np.loadtxt(root/'held.csv',delimiter=',',skiprows=1)
    assert len(frames)==len(recorded)==300
    out=[]
    for i,im in enumerate(frames):
        x0,n=t.locate(im)
        assert np.allclose(x0,recorded[i,4:6],atol=.0002) and n==round(recorded[i,6])
        pts=points(t,im)
        u=unit(pts,True)
        out.append(np.r_[x0@basis, n,fit(unit(pts,False)),fit(u),fit(u,104),fit(u,106),fit(u,105,True)])
    data=np.array(out)
    assert np.max(np.abs(data[:,:2]-data[:,3:5]))<.0001
    return data
if __name__=='__main__':
    data=analyze(np.load(root/'held-frames.npy',mmap_mode='r'))
    groups=['pinhole105','sdk105','sdk104','sdk106','apparent']
    header=['base_x_mm','base_y_mm','support']+[g+'_'+v for g in groups for v in ['base_x_mm','base_y_mm','r_mm','support','median_abs_residual_mm']]
    np.savetxt(root/'position.csv',data,delimiter=',',header=','.join(header),comments='',fmt='%.6f')
    for j,g in enumerate(groups):
        k=3+5*j
        x=data[:,k:k+5]
        print(g,'median',np.round(np.median(x,0),3),'p5/95 radius',np.round(np.percentile(x[:,2],[5,95]),3),'distance from baseline',np.round(np.percentile(np.linalg.norm(x[:,:2]-data[:,:2],axis=1),[5,50,95]),3),'support',np.percentile(x[:,3],[0,100]))
    print('one mm smaller/larger than 105',np.median(np.linalg.norm(data[:,8:10]-data[:,13:15],axis=1)),np.median(np.linalg.norm(data[:,8:10]-data[:,18:20],axis=1)))
