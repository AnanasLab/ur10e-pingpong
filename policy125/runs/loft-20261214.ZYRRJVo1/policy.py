"""Participant in the Sorbonne Lab obs -> (q_target, opening) format."""
from types import SimpleNamespace
from forecast import predict,ray_pair,ctrl,cameras,DT,P
from drive import issue
from pixels import detect
import numpy as np
from pathlib import Path
BASE=Path(__file__).parent
def directions(q):
    r=cameras(ctrl.poses(ctrl.target(q,.0285)))
    return r['wrist'],r['left']
def position(T,D,obs,cal,aux=None):
    A=T[:3,3];ray=T[:3,:3]@obs[:3]
    r=obs[3]+cal
    mono=A+ray*r-P
    if aux is not None and np.isfinite(aux).all():
        pt=ray_pair(A,ray,D[:3,3],D[:3,:3]@aux[:3])-P
        if np.linalg.norm(pt-mono)<.025:return mono,pt,True
    return mono,mono,False
class Participant:
    def __init__(self,method='mlp',mode='mono',n=6,kp=.94,kv=.30,cal=0.):
        self.method=method;self.kp=kp;self.kv=kv
        self.mode=mode;self.n=n;self.cal=cal
        with np.load(BASE/f'net_{mode}_{n}.npz') as model:self.w=list(model.values())
        self.reset()
    def reset(self):
        self.history=[];self.pred=[];self.up=None;self.stamp=-1.
        self.tilt=np.zeros(2);self.valid=0;self.exposures=0;self.started=-1.;self.xy=None;self.aim=None;self.lead=None
    def take(self,now,t,one,both,flag):
        self.exposures+=1
        if not np.isfinite(one).all() or np.linalg.norm(one[:2])>.14:return
        if self.mode=='mono' or (self.mode=='early' and one[2]>=.07):flag=False
        self.valid+=1
        pt=both if flag else one
        if self.history:
            last=self.history[-1]
            if (t-self.started>.150 and t-last[0]<.045 and one[2]-last[1][2]>.006
                and last[1][2]<.062 and t>.095):
                self.up=len(self.history);self.started=t
        self.history.append((t,one,pt,flag))
        update=self.up is not None and len(self.history)-self.up==self.n
        if not update and self.method not in ('pd','track','hybrid','physics'):return
        hh=self.history[-self.n:]
        if len(hh)<4:return
        z=np.array([h[1] for h in hh]);p=np.array([h[2] for h in hh]);ts=np.array([h[0]-t for h in hh]);m=np.array([h[3] for h in hh])
        v=(ts-ts.mean())@p/np.sum((ts-ts.mean())**2)
        latest=p.mean(0)-ts.mean()*v
        tau=(v[2]-9.81*ts.mean());height=latest[2]-.022
        tau=(tau+np.sqrt(max(0.,tau*tau+19.62*height)))/9.81
        dest=latest[:2]+tau*v[:2]
        if update and self.method=='physics':
            h=p[:,2]+4.905*ts**2
            vz=(ts-ts.mean())@h/np.sum((ts-ts.mean())**2)
            tau=(vz+np.sqrt(max(0.,vz*vz+19.62*(h.mean()-vz*ts.mean()-.022))))/9.81
            dest=latest[:2]+tau*v[:2]
        if update:
            X=np.c_[p,z,ts,m].ravel()
            if self.method in ('mlp','hybrid'):
                # A duration constant in training carries no timing information when the clock phase changes.
                X[self.w[1]<2.e-6]=self.w[0][self.w[1]<2.e-6]
                result=predict(X,self.w)*.001;dest=result[:2];tau=result[2]
            self.aim=dest.copy();self.lead=t+tau
            self.pred.append([now,t,*dest,t+tau,float(m.sum())])
        if self.method=='pd':dest=latest[:2]+.09*v[:2]
        if self.method in ('hybrid','track','physics'):
            # Start translating while the first observations are still arriving.
            dest=latest[:2]+.14*v[:2]
            if self.method in ('hybrid','physics') and self.lead is not None and self.lead>now and self.lead-t<.24:
                dest=dest*.45+self.aim*.55
            self.xy=(dest, v[:2])
        if self.method!='level':
            # Set the surface normal to reduce outgoing lateral drift.
            vxy=(dest-p[0,:2])/max(.1,tau-ts[0]) if self.method=='mlp' else v[:2]
            self.tilt=np.clip(-self.kp*dest-self.kv*vxy,-.085,.085)
    def policy(self,o):
        now=o['time']
        if o['image'] is not None:
            t=now-o['image_age']
            if t>self.stamp+.0001:
                self.stamp=t
                a=detect(o['image']);aux=o.get('left')
                b=None if aux is None else detect(aux,'left')
                self.take(now,t,*position(*directions(o['q_image']),a,self.cal,b))
        c=SimpleNamespace(frames=ctrl.poses(ctrl.target(o['q'],o['gripper_width'])))
        speed=None
        if self.xy is not None:
            pos,vel=self.xy
            from drive import tool
            speed=np.clip((pos*.82-(tool(c)-P)[:2])*6+.22*vel,-.19,.19)
        return issue(c,o,round(now/DT)+1,1.45,self.tilt,speed),.0285
def policy(obs):
    global controller
    if obs['time']==0:controller=Participant('physics',kp=.35,kv=.16,cal=float(np.loadtxt(BASE/'cal_single.txt')))
    return controller.policy(obs)
