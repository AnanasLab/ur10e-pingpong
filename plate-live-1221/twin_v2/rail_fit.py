"""Subpixel silhouette refinement of PLA rails on the 150 mm plate."""
import numpy as np
import cv2 as cv
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from projection import project,CAMS
OFF=np.array([[92,0],[64,0],[266,0]])

def edges(j,sign):
    # Outer silhouette. Side views see the top of the far rail
    # and the underside of the near rail.
    for s in (-1,1):
        z=.00266 if j==0 or s!=sign else -.00988
        yield [s*.0798,-.07855,z],[s*.0798,.07855,z]
    for s in (-1,1):
        z=0. if s<0 else -.00508
        yield [-.0712,s*.075,z],[.0712,s*.075,z]

def refine(ims,x,B):
    clouds=[]
    for j,im in enumerate(ims):
        gray=cv.cvtColor(im,cv.COLOR_RGB2GRAY).astype(np.float32)
        sign=np.sign((np.array(CAMS[j]['T'])[:3,3]-x)@B[:,0])
        center=project(x[None],j)[0]-OFF[j]
        for k,(a,b) in enumerate(edges(j,sign)):
            ab=np.array([a,b])
            p,q=project(x+ab@B.T,j)-OFF[j]
            n=(q-p)[[1,0]]*[-1,1];n/=np.linalg.norm(n);n*=np.sign(n@(p-center))
            pos=p+(q-p)*np.linspace(.13,.87,35)[:,None]
            zone=12 if not j else 7
            t=np.arange(-zone,zone+.1,.25)
            pts=pos[:,None]+n*t[:,None]
            line=cv.remap(gray,pts.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            diff=line[:,:-6]-line[:,6:]
            score=diff*np.exp(-.5*(t[3:-3]/(zone*.72))**2)
            i=np.arange(len(pos));h=np.argmax(score,axis=1)
            valid=(diff[i,h]>24)&(line[i,h]>115)
            near=np.maximum(0,diff)*np.exp(-.5*((np.arange(diff.shape[1])-h[:,None])/3)**2)
            loc=near@t[3:-3]/np.maximum(near.sum(1),1)
            if valid.sum()<14:continue
            co=valid&(abs(loc-np.median(loc[valid]))<2.0)
            if co.sum()<12:continue
            clouds.append((j,ab,(pos+n*loc[:,None])[co]+OFF[j]))
    if len(set(j for j,_,_ in clouds))<2:return x,B
    def err(z):
        rot=Rotation.from_rotvec(z[3:]).as_matrix()@B
        r=[]
        for j,ab,pts in clouds:
            p,q=project(x+z[:3]+ab@rot.T,j)
            n=(q-p)[[1,0]]*[-1,1]/np.linalg.norm(p-q)
            r.extend(((pts-p)@n)/(1.65 if j==0 else 1.))
        return np.r_[r,z[:3]/.0015,z[3:]/.016]
    z=least_squares(err,np.zeros(6),loss='soft_l1',f_scale=.65).x
    return x+z[:3],Rotation.from_rotvec(z[3:]).as_matrix()@B

