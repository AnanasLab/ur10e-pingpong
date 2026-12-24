"""RGB observation frontend. No object poses or segmentation from the simulator."""
import numpy as np,cv2 as cv,os
ROOM_COLOR=os.getenv("PING_DETECTOR","brightness")=="chroma"
from sorbonne.model import RIG
from functools import lru_cache
cv.setNumThreads(1)
@lru_cache(None)
def optics(view):
    r=RIG[view];K=np.array(r['K']);d=np.array(r['D'])
    if view=='wrist':
        K[:2,2]+=.5;K[:2]*=np.array([[424/1280],[240/720]]);K[:2,2]-=.5
    return K,d
def detect(rgb,view='wrist'):
    if view=='wrist':
        if rgb.shape[1]!=424:rgb=cv.resize(rgb,(424,240),interpolation=cv.INTER_AREA)
        x0=0;lo,hi=210,1110
    else:
        # Crop fixed work volume in the D455, independent of ball position.
        rgb=rgb[:320,150:570];x0=150;lo,hi=440,2100
    if ROOM_COLOR and view=='wrist':
        # The white backdrop is as bright as the ball in SceneAtlas. Its blue-green
        # contrast is different under this calibrated camera response.
        blue=rgb[:,:,2]
        delta=cv.subtract(blue,rgb[:,:,1],dtype=cv.CV_16S)
        mask=cv.inRange(delta,2,55) & cv.inRange(blue,96,255)
    else:
        hsv=cv.cvtColor(rgb,cv.COLOR_RGB2HSV)
        mask=cv.inRange(hsv,(0,0,121 if view=='wrist' else 181),(179,105,255))
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))
    outlines,_=cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(mask,outlines,-1,255,-1)
    counts,labels,stats,centers=cv.connectedComponentsWithStats(mask,8)
    sel=[]
    for i in range(1,counts):
        x,y,w,h,s=stats[i]
        if lo<s<hi and x>0 and y>0 and .79<w/h<1.24 and .68<s/(w*h)<.86 and x+w<rgb.shape[1] and y+h<rgb.shape[0]:
            sel.append((abs(.785-s/(w*h))+.5*abs(1-w/h),i))
    if not sel:return np.full(4,np.nan)
    i=min(sel)[1];x,y,w,h,s=stats[i]
    u,v=centers[i]+[x0,0]
    K,d=optics(view)
    delta=np.array([[0.,0.],[.5,0.],[-.5,0.],[0,.5],[0,-.5]])
    a=cv.undistortPoints((delta+[u,v])[:,None,:],K,d).reshape(-1,2)
    a=np.c_[a,np.ones(len(a))];a/=np.linalg.norm(a,axis=1)[:,None]
    z=s*np.linalg.norm(np.cross(a[1]-a[2],a[3]-a[4]))/(2*np.pi)
    return np.r_[a[0],.02/np.sqrt(2*z-z*z)]
