"""Causal matching along the wrist ray on a sphere of known radius. Uses RGB and calibration only."""
import numpy as np, cv2 as cv
from pixels import optics
from drive import P
from timed import Anticipate,directions
from rig import NAMES
from sorbonne.model import cameras
from drive import ctrl,Q

ANGLE=np.arange(36)*np.pi/18
CIRCLE=np.stack([np.cos(ANGLE),np.sin(ANGLE)],1)
DIST=np.arange(-.016,.0161,.0005)
def refine(image,side,T,eye,mono,origin=(0,0)):
    # Project the outline of each candidate sphere into the D455, including perspective.
    ray=P+mono-eye
    ray=ray/np.linalg.norm(ray)
    xyz=(P+mono-T[:3,3]+DIST[:,None]*ray)@T[:3,:3]
    if xyz[:,2].min()<.1:return None
    r=np.linalg.norm(xyz,axis=1)
    z=xyz/r[:,None]
    x=np.stack([z[:,2],np.zeros(len(r)),-z[:,0]],1)
    x/=np.linalg.norm(x,axis=1)[:,None]
    y=np.cross(z,x)
    tangent=.020/np.sqrt(r**2-.020**2)
    offset=(CIRCLE[None,:,0:1]*x[:,None]+CIRCLE[None,:,1:2]*y[:,None])*tangent[:,None,None]
    K,d=optics(side)
    pts=z[:,None]+offset
    uv=cv.projectPoints(pts.reshape(-1,3),np.zeros(3),np.zeros(3),K,d)[0].reshape(len(r),len(CIRCLE),2)
    uv-=origin
    if not (np.min(uv)>1 and uv[:,:,0].max()<image.shape[1]-2 and uv[:,:,1].max()<image.shape[0]-2):return None
    # Integrated edge along the entire silhouette. Saturate individual edges to limit clutter.
    normal=uv-uv.mean(1)[:,None]
    normal*=.85/np.linalg.norm(normal,axis=2)[:,:,None]
    p=cv.remap(image,(uv-normal).astype('f'),None,cv.INTER_LINEAR)
    q=cv.remap(image,(uv+normal).astype('f'),None,cv.INTER_LINEAR)
    mag=cv.absdiff(p,q).max(2).clip(max=40).astype(float)
    scores=mag.mean(1)
    i=int(scores.argmax())
    if i==0 or i==len(r)-1 or scores[i]<13. or (mag[i]>11).sum()<17:return None
    idx=np.arange(len(r))
    w=np.maximum(scores-scores[i]*.70,0)**2*(abs(idx-i)<=7)
    best=(w@DIST)/sum(w)
    return mono+ray*best,float(scores[i])

class Fusion(Anticipate):
    def reset(self):
        super().reset()
        self.sideq={};self.origins={};self.fused={};self.rays=[];self.fits=[]
        self.cams=cameras(ctrl.poses(ctrl.target(Q,.0285)))
    def policy(self,o):
        for t,q,_ in o['frames']:
            self.origins[round(t*1000)]=q
        for side,stamp,img in o['sides']:
            self.sideq[stamp]=(side,img)
        return super().policy(o)
    def after_observations(self,now):
        # A frame may arrive before or after the matching wrist exposure.
        active=self.history[-24:]
        mono={round(t*1000):x for t,x in active}
        for stamp in list(self.sideq):
            if stamp*.001<now-.32:
                self.sideq.pop(stamp);continue
            if stamp not in mono:continue
            side,img=self.sideq.pop(stamp)
            raw=mono[stamp]
            eye=directions(self.origins[stamp])[0][:3,3]
            result=refine(img,side,self.cams[side],eye,raw)
            if result is None:continue
            xyz,score=result
            self.fused[stamp]=xyz[1]
            self.rays.append([now,stamp*.001,NAMES.index(side),*raw,*xyz,score])
        if len(self.history)<3:return
        start=0 if self.up is None else self.up
        hh=self.history[max(start,len(self.history)-18):]
        pts=[(t,self.fused[round(t*1000)]) for t,_ in hh if round(t*1000) in self.fused]
        if len(pts)<2:return
        # Retain the wrist's X and vertical phase. Re-estimate Y velocity and intercept
        # using only already delivered, matched samples from the current flight.
        t,y=np.asarray(pts).T
        b=t-t.mean();v=(b@(y-y.mean()))/(b@b)
        if abs(v)>.35:return
        self.vxy[1]=v
        self.xy[1]=y.mean()+v*(self.txy-t.mean())
        self.fits.append([now,self.txy,self.xy[1],v,len(pts)])
