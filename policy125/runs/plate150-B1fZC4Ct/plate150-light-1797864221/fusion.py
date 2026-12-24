"""Only timestamped, delayed detector results enter the tracker."""
import numpy as np, cv2 as cv
from projection import CAMS,project
from pathlib import Path
import json
OFF=np.array([[92,0],[64,0],[266,0]])
DELAY=np.load('actor_ms.npy')*.001
def ray(j,uv):
    c=CAMS[j];T=np.array(c['T'])
    p=cv.undistortPoints(np.asarray(uv,float).reshape(1,1,2),np.array(c['K']),np.array(c['D'])).reshape(-1)
    v=T[:3,:3]@np.r_[p,1.]
    return T[:3,3],v/np.linalg.norm(v)
def view(j,b):
    if b[4]<.25:return
    loc=b[:2]-.5
    size=240 if j==0 else 320
    if np.min(np.minimum(loc,size-loc)-b[2:4]/2)<1.5:return
    return loc+OFF[j]
class Tracker:
    def __init__(self):
        self.history=[]; self.fall=False; self.last={}; self.first=None
    def push(self,ts,miss,boxes):
        # Coherent descent in both side views is usable even for truncated boxes.
        down=0
        for j in (1,2):
            box=boxes[j]
            if miss[j] or box[4]<.25:continue
            t=ts[j]
            if j in self.last:
                u,old=self.last[j]
                dt=t-u
                if .008<dt<.040 and (box[1]-old[1])>.30*dt/.04*max(box[2],old[2]) and abs(box[0]-old[0])<max(box[2],old[2])*.5:down+=1
            self.last[j]=(t,box.copy())
        if down==2:self.fall=True
        valid=[(j,view(j,b)) for j,b in enumerate(boxes) if not miss[j]]
        rays=[(ts[j],*ray(j,uv)) for j,uv in valid if uv is not None]
        if len(rays)<2:return
        t=np.mean([r[0] for r in rays])
        if self.history and t<=self.history[-1][0]:return
        past=[r for r in self.history if t-r[0]<.085]
        dv=np.zeros(3);g=np.array([0,0,-9.81])
        if len(past)>=2:
            dt=past[-1][0]-past[0][0]
            dv=(past[-1][1]-past[0][1])/dt
            if dv[2]<-.15:dv+=g*(t-past[-1][0]+.5*dt)
        M=np.zeros((3,3));v=np.zeros(3)
        for t0,o,u in rays:
            a=np.eye(3)-np.outer(u,u)
            M+=a;v+=a@(o-dv*(t0-t)-.5*g*(t0-t)**2)
        p=np.linalg.solve(M,v)
        if any((p-o)@u<0 for _,o,u in rays):return
        if len(past)>=2:
            z0=past[0][1][2]
            if z0-p[2]>.016 and (z0-p[2])/(t-past[0][0])>.32:self.fall=True
        self.history.append((t,p))
        return t,p,self.fall
def audit(i):
    seq=np.load('frames/seq%d.npz'%i)
    labels=np.load('frames/labels%d.npz'%i)
    det=np.load('frames/boxes%d.npy'%i)[:,:,0]
    t0=float(labels['release']);end=float(labels['impact'])
    xyz=labels['xyz'];camera=[]
    for j in range(3):
        size=240 if j==0 else 320
        px=project(xyz[:,j],j)-OFF[j]
        b=det[:,j]
        err=np.linalg.norm(px-(b[:,:2]-.5),axis=1)
        active=~seq['miss'][:,j]
        valid=active & (np.min(np.minimum(px,size-px),axis=1)>0)
        good=valid & (b[:,4]>=.25) & (err<np.maximum(5,b[:,2]*.5))
        camera.append([int(good.sum()),int(valid.sum())])
    rows=[];first=None;tracker=Tracker()
    for k in np.argsort(seq['ready']):
        ts=seq['stamp'][k]
        pred=tracker.push(ts,seq['miss'][k],det[k])
        if tracker.fall and first is None:
            first=np.ceil((np.ceil(seq['ready'][k]*60)/60+DELAY[k%len(DELAY)])/.008)*.008
        if pred is None:continue
        t,p,hit=pred
        # Labels consumed strictly downstream, for diagnostics only.
        gt=np.array([np.interp(t,seq['stamp'][:,0],xyz[:,0,h]) for h in range(3)])
        err=np.linalg.norm(p-gt)*1000
        ready=seq['ready'][k]
        tick=np.ceil(ready*60)/60
        cmd=np.ceil((tick+DELAY[k%len(DELAY)])/.008)*.008

        rows.append([t,ready,cmd,*p,err])
    obs=np.array(rows).reshape(-1,7)
    np.save('frames/track%d.npy'%i,obs)
    flying=(obs[:,0]>t0)&(obs[:,0]<end)
    return dict(seed=i,views=camera,n=len(det),grids=len(rows),during=int(flying.sum()),flight_error_mm=obs[flying,-1].tolist(),release=t0,impact=end,first=first,lead_ms=None if first is None else round((end-first)*1000,1))
if __name__=='__main__':
    data=[audit(i) for i in range(1,7)]
    Path('tracking.json').write_text(json.dumps(data,indent=2))
    print(np.sum([r['views'] for r in data],axis=0))
    for r in data:print(r['seed'],round(r['release'],2),r['n'],r['grids'],r['during'],r['lead_ms'])
    print('flight mm',np.percentile(sum((r['flight_error_mm'] for r in data),[]),[50,90,95,100]))

