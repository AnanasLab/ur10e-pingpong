"""Offline only: noisy three-camera bearings, real planner, delayed ideal joint tracking.
No connections or hardware commands. Measure flight duration and apex after contact.
"""
import sys, json
import numpy as np
import torch
from adapter import Bridge, feedback, DT, Q, blade, D
from model import cfg, ZERO, poses
from tracker import Track
sys.path.append(str(D.parent / 'PingRestitution'))
from fast import bounce
torch.set_num_threads(1)

def wrist(x):
    T=poses(x)['tcp'].copy()
    T[:3,3]-=T[:3,:3]@np.asarray(cfg['links'][8])[:3,3]+ZERO
    return (T@np.asarray(cfg['wrist']))[:3]

class Observer:
    def __init__(self):
        self.det=Track()
        self.first=None
        self.forecast=None
        self.previous=None
        self.num=0

    def expose(self,xyz,x,t,rng):
        cam=self.det.cam
        T=cam.T[None,:,:3].clone()
        T[0,0]=torch.tensor(wrist(x),dtype=torch.float32)
        uv,visible=cam.project(torch.tensor(xyz[None],dtype=torch.float32),T)
        pixels=uv[0].numpy()+cam.sigma.numpy()*rng.standard_normal((3,2))
        seen=visible[0].numpy() & (rng.random(3)>.025)
        return [[j,t+.07,*p,.95,0.,bool(seen[j])] for j,p in enumerate(pixels)]

    def update(self,items,t,measured_wrist):
        # On the predicted contact discard the old flight, including late exposures.
        # This follows Fast.step, without reading ground-truth hits.
        if self.forecast is not None and t>=self.forecast:
            self.previous=self.forecast
            self.forecast=None
            self.det.packets.clear()
            self.det.pending.clear()
        if self.previous is not None:
            items=[a for a in items if a[1]-.07>=self.previous]
        track=self.det.update(items,t,measured_wrist)
        if track is None:return False
        if track[10]:
            if self.first is None:
                if track[8]<.10:return False
                self.first=t
            if self.forecast is None:self.num+=1
            self.forecast=t+track[8]
        if self.first is None:return False
        return (t-self.first,track)

def run(seed,active,lag=9,e=.729):
    rng=np.random.default_rng(seed)
    x=np.r_[rng.uniform(-.01,.01,2),rng.uniform(.44,.50)]
    v=np.r_[rng.uniform(-.05,.05,2),0.]
    spin=np.zeros(3)
    params=np.array([e,.1,.35,0.,0.])
    def accel(v):return np.array([0.,0.,-9.81])-.1*np.linalg.norm(v)*v
    cam=Observer()
    arm=Bridge()
    pos=181
    start=feedback(Q,pos)
    arm.reset(start)
    q=start.copy()
    delay=[start.copy() for _ in range(lag)]
    dq=np.zeros(6)
    images=[]
    hits=[]
    peak=0.
    reason='time'
    try:
        for i in range(720):
            t=i*DT
            p,R,_=blade(poses(q))
            n=-R[:,1]
            packet=False
            if int(i*60*DT)>int((i-1)*60*DT) or i==0:
                images.append((t+.07,cam.expose(x,q,t,rng),wrist(q)))
            if images and t>=images[0][0]:
                _,items,T=images.pop(0)
                packet=cam.update(items,t,T)
            if active and cam.first is not None:
                try:goal=arm.drive(q,dq,packet)
                except (RuntimeError,ValueError) as exc:
                    reason=str(exc)
                    break
                delay.append(feedback(goal,pos))
            else:
                delay.append(start)
            nxt=delay.pop(0)
            dq=(nxt[:6]-q[:6])/DT
            q=nxt
            endp,R,_=blade(poses(q))
            endn=-R[:,1]
            a=accel(v)
            end=x+DT*(v+.5*DT*a)
            d=(x-p)@n-.02
            tail=(end-endp)@endn-.02
            peak=max(peak,x[2]-p[2]-.02)
            if d>0 and tail<=0:
                h=DT*d/(d-tail)
                point=x+h*(v+.5*h*a)
                off=point-(p+(endp-p)*(h/DT))-.02*endn
                if np.linalg.norm(off)>=.075:
                    reason='miss'
                    break
                rel=(endp-p)/DT-endn*((endn-n)@off/DT)
                incoming=v+h*a
                out,spin=[z[0].numpy() for z in bounce(*(torch.from_numpy(z[None]) for z in (incoming,rel,spin,endn,off,params)))]
                hits.append(dict(t=t+h,up=rel[2],incoming=incoming[2],out=out[2],apex=peak,forecasts=cam.num))
                if len(hits)>1 and hits[-1]['t']-hits[-2]['t']<.2:
                    reason='short'
                    break
                if len(hits)>=11:
                    reason='ten'
                    break
                left=DT-h
                a=accel(out)
                v=out+left*a
                x=point+left*(out+.5*left*a)+.00001*endn
                peak=0.
            else:
                x=end
                v=v+DT*a
            if x[2]<-.065:
                reason='lost'
                break
        return dict(seed=seed,active=active,lag=lag*DT,e=e,trigger=cam.first,forecasts=cam.num,
                    hits=hits,reason=reason,decisions=arm.calls,
                    returns=max(0,len(hits)-1-int(reason=='short')))
    finally:arm.close()

if __name__=='__main__':
    from collections import Counter
    results=[]
    for seed in range(int(sys.argv[1])):
        for active in [False,True]:
            row=run(seed,active)
            print(seed,active,row['reason'],row['returns'],row['forecasts'],[round(h['apex']*100,1) for h in row['hits']],flush=True)
            results.append(row)
    (D/'rally_probe.json').write_text(json.dumps(results,indent=2))
    for active in [False,True]:
        rows=[r for r in results if r['active']==active]
        print(active,Counter(r['returns'] for r in rows),Counter(r['reason'] for r in rows))
