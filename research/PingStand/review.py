"""Check rays for a stationary ball, with the arm at the PingVision reference pose."""
import json,sys,itertools
from pathlib import Path
import numpy as np
import cv2 as cv
rig=json.loads((Path(__file__).resolve().parent.parent/'PingVision/views.json').read_text())
windows=[(92,0,240),(64,0,320),(266,0,320)]
def rays(j,uv):
    cfg=rig[j]
    T=np.array(cfg['T'])
    xy=cv.undistortPoints(np.array(uv,dtype=float).reshape(-1,1,2),np.array(cfg['K']),np.array(cfg['D'])).reshape(-1,2)
    d=np.einsum("ni,ji->nj",np.c_[xy,np.ones(len(xy))],T[:3,:3])
    return T[:3,3],d/np.linalg.norm(d,axis=1)[:,None]
def solve(uv):
    A=[];b=[]
    for j,u in uv.items():
        o,d=rays(j,u)
        m=np.eye(3)-np.outer(d,d)
        A.append(m);b.append(m@o)
    s=np.linalg.lstsq(np.vstack(A),np.hstack(b),rcond=None)[0]
    dist=[np.linalg.norm(m@s-z) for m,z in zip(A,b)]
    return s,np.array(dist)
def analyze(folder):
    uv={};clock=[];scores=[]
    for j,(x,y,w) in enumerate(windows):
        ts=np.load(folder/f'time{j}.npy')[:,0]
        b=np.load(folder/f'box{j}.npy')
        ball=b[:,0];a=ball[:,:2];half=ball[:,2:4]/2
        good=(ball[:,4]>=.25)&((a-half).min(1)>1.5)&((a+half).max(1)<w-1.5)
        if np.any(good):
            uv[j]=np.median(a[good],0)+[x-.5,y-.5]
            print(j,'ball center',uv[j].round(2),'std',a[good].std(0).round(2))
        clock.append(ts)
        scores.append(np.c_[good,b[:,1,4]>=.5])
    t=clock[0]
    ids=[np.abs(c[:,None]-t).argmin(0) for c in clock]
    within=np.ptp([c[i] for c,i in zip(clock,ids)],0)<=.015
    count=np.stack([s[i] for s,i in zip(scores,ids)]).sum(0)
    print('Arrival-time groups within 15ms',within.sum(),'out of',len(t),'ball and pad histograms',*[np.bincount(a,minlength=4) for a in count[within].T])
    if len(uv)>=2:
        p,errors=solve(uv)
        print('median triangulation mm',np.round(1000*p,2),'distance to rays mm',np.round(1000*errors,2))
        for i,j in itertools.combinations(uv,2):
            s,d=solve({i:uv[i],j:uv[j]})
            print(i,j,'pair mm',np.round(1000*s,2),'ray gap mm',round(1000*d.sum(),2))
if __name__=='__main__':
    for d in sys.argv[1:]:analyze(Path(d))
