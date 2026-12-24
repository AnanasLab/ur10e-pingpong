"""Pose replay and a separate depth-tested label pass inside the Sorbonne renderer."""
from pathlib import Path
import sys,os,types
import numpy as np,cv2 as cv
from experiment import lens
from rig import configure,ctrl,NAMES,P
from flights import Task
from sensor import render_on
from sorbonne.model import cameras
from scipy.spatial.transform import Rotation
import native_size
SIZES=[(424,240),(640,480),(640,480)]
sys.modules['simworker']=types.SimpleNamespace(NAMES=NAMES,SIZES=SIZES,lens=lens)
native_size.configure_mode("low")
cv.setNumThreads(1)
def mount(G):
    nx,ny,nz=G[3:6]
    a=np.array([1-nx*nx/(1+nz),-ny*nx/(1+nz),-nx])
    b=np.array([-nx*ny/(1+nz),1-ny*ny/(1+nz),-ny])
    return np.stack([a,b,G[3:6]],1)@Rotation.from_euler('z',G[7],degrees=True).as_matrix()
def setup():
    configure()
    task=Task(False,width=.0285,d=25)
    render_on(task,NAMES)
    task.reset()
    return task
def replay(task,row,G,side,ballR,empty=False,withlabels=True):
    L=ctrl.poses(ctrl.target(row[:6],.0285))
    T=L['tool0']
    B=T[:3,:3]@np.array([[1,0,0],[0,0,-1],[0,1,0]])
    p=T[:3,3]+T[:3,:3]@[.001741886,-.006,.36]
    R=B@mount(G)@np.diag([-1,-1,1])
    scene=task.e.scene;obj=scene.truth['objects']
    rake=obj['racket']['pose']
    rake[:3,:3]=R@(np.diag([-1,1,-1]) if side else np.eye(3))
    rake[:3,3]=p+B@G[:3]-R@[0,-.129,.006]
    assert np.max(abs(rake[:3,3]-(p+B@(G[8:11]-[0,.129,.006]))))<2e-6
    obj['ball']['pose'][:3,:3]=ballR
    obj['ball']['pose'][:3,3]=P+row[6:9] if not empty else P+[0.,0.,4.]
    cams=cameras(L)
    ims=scene.capture(L,obj)
    masks=scene.labels(L,obj) if withlabels else None
    return ims,masks,np.stack([cams[k] for k in NAMES]),p,B
if __name__=="__main__":
    d=dict(np.load('traj.npz'))
    with setup() as task:
        for i in (0,int(np.nonzero(d['side']!=d['side'][0])[0][0])):
            for frame in (0,16):
                I,M,C,p,B=replay(task,d['state'][i,frame],d['grip'][i],d['side'][i],np.eye(3))
                print('frame',i,frame,d['side'][i],p,B,flush=True)
                out=[]
                for j,k in enumerate(NAMES):
                    m=M[k]; a=I[k][:,:,::-1].copy()
                    for label,color in [(91,(0,250,250)),(92,(90,255,0)),(93,(255,150,0))]:
                        g=(m==label).astype('uint8')
                        print(k,label,cv.boundingRect(g),g.sum())
                        cv.drawContours(a,cv.findContours(g,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,color,1)
                    out.append(np.pad(a,((0,480-a.shape[0]),(0,640-a.shape[1]),(0,0))))
                cv.imwrite(f"preview{d['side'][i]}_{frame}.jpg",np.hstack(out))
