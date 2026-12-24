"""Relative plate registration in the aligned pose, fixed cameras only."""
from pathlib import Path
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from projection import project,CAMS
CENTER=np.array([.1,-.98,.21208])
def corners(j):
    sign=np.sign(CAMS[j]['T'][0][3]-CENTER[0])
    return np.array([[s*.0798,y*.07855,-.00988 if s==sign else .00266] for s,y in [(-1,-1),(1,-1),(1,1),(-1,1)]])
def register(images,ref):
    residuals=[]
    for j in (1,2):
        def gray(img):return cv.cvtColor(img,cv.COLOR_RGB2GRAY)
        a,b=gray(ref[str(j)]),gray(images[j])
        pts=corners(j);off=[64 if j==1 else 266,0]
        base=project(CENTER+pts,j)-off
        t=np.linspace(.09,.91,19)[:,None]
        clouds=[]
        for i,p in enumerate(base):
            v=base[(i+1)%4]-p
            n=v[[1,0]]*[-1,1]/np.linalg.norm(v)
            clouds.append((p+v*t,n))
        src=np.concatenate([c for c,n in clouds]).astype('f')
        opts=dict(winSize=(15,15),maxLevel=1)
        dst,ok,_=cv.calcOpticalFlowPyrLK(a,b,src,None,**opts)
        back,ok2,_=cv.calcOpticalFlowPyrLK(b,a,dst,None,**opts)
        mask=(ok[:,0]>0)&(ok2[:,0]>0)&(np.linalg.norm(back-src,axis=1)<.9)
        if mask.sum()<len(src)//2:return None
        normals=np.repeat([n for c,n in clouds],len(t),axis=0)
        residuals.append((j,pts,base,dst-src,normals,mask))
    def error(z):
        out=[]
        R=Rotation.from_rotvec(z[3:]).as_matrix()
        for j,pts,base,delta,normals,mask in residuals:
            shift=project(CENTER+z[:3]+pts@R.T,j)-project(CENTER+pts,j)
            d=np.vstack([s+t*(q-s) for s,q in zip(shift,np.roll(shift,-1,axis=0))])
            out.extend(np.sum((d-delta)*normals,axis=1)[mask])
        return np.array(out)
    fit=least_squares(error,np.zeros(6),loss='soft_l1',f_scale=.28)
    return CENTER+fit.x[:3],Rotation.from_rotvec(fit.x[3:]).as_matrix(),np.median(abs(fit.fun))

def register_plate(images,R):
    with np.load(Path(__file__).resolve().parents[1]/'rail_refs.npz') as refs:
        results=[register(images,{str(j):refs[tag+str(j)] for j in (1,2)}) for tag in ('6126','6200','6313')]
    results=[row for row in results if row is not None]
    if len(results)<2:
        raise RuntimeError('Не удалось совместить кромки на двух боковых камерах')
    n=np.median([row[1][:,2] for row in results],axis=0)
    n/=np.linalg.norm(n)
    v=np.cross(R[:,2],n)
    K=np.array([[0.,-v[2],v[1]],[v[2],0.,-v[0]],[-v[1],v[0],0.]])
    return np.median([row[0] for row in results],axis=0),(np.eye(3)+K+K@K/(1+R[:,2]@n))@R

