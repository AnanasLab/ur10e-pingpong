"""Diagnostic port of the Lab velocity interface to the Winter pose. Never sends robot commands."""
from tiny import evaltiny
import numpy as np
from player150 import Player
from winter150 import Bench,ctrl,Q,FACE,WIDTH
import stroke as st
st.configure(3.,True,e=.78)
st.LEAD=.115
WINTER=True
axis=-1.25*np.array([.992076,-.125525])
normal_per_z=axis[::-1]*[1.,-1.]
D=.008
def geom(q,ref):
    f=ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]])
    tool=f['tool0']
    R=tool[:3,:3]@ref[:3,:3].T
    p=tool[:3,3]+R@(FACE-ref[:3,3])
    J=ctrl.jac(f)
    J[:3]+=np.cross(J[3:].T,p-f['tcp'][:3,3]).T
    return p-FACE,R@np.diag([-1.,-1.,1.]),J
def ik(q,dq,ref,target):
    p,B,J=geom(q,ref)
    v=J@dq
    inc=np.clip(target[:3]-v[:3],[-.0068,-.0068,-.0384],[.0068,.0068,.0384])
    residual=B[:2,2]-target[3:]-normal_per_z*(p[2]-.025)
    omega=v[3:5]-axis*v[2]
    acc=np.clip(121*residual[::-1]*[1.,-1.]-16*omega,-1.8,1.8)
    cmd=np.r_[v[:3]+inc,v[3:5]+D*acc+axis*inc[2],0.]
    u=np.linalg.solve(J,cmd)
    u/=max(1.,np.max(np.abs(u))/.56,np.linalg.norm(u)/.96)
    speed=np.max(abs(u));ticks=np.clip(np.ceil(speed/(2*D)),1,100)
    dist=ticks*D*(speed-(ticks-1)*D)
    if WINTER:
        dist=max(D*speed,np.sqrt(ctrl.SPEED[0])*speed**1.5/(1.5*ctrl.BRAKE[0]))
    return np.clip(q+u*(dist/max(speed,1e-13)),ctrl.MIN[:6],ctrl.MAX[:6])
class Plant(Bench):
    def advance(self):
        if not hasattr(self,'held_twist'):return super().advance()
        now=self.d.time-self.base
        while self.queued and self.queued[0][0]<=now:
            self.held_twist=self.queued.pop(0)[1]
        if self.held_twist is not None:self.goal=ik(self.control.x[:6],self.control.v[:6],self.ref,self.held_twist)
        return super().advance()
class Legacy(Player):
    def __init__(self,neutral,b):
        super().__init__(neutral)
        self.b=b
        self.buf=np.zeros((36,36))
        self.legacy_plan=None
        b.ref=ctrl.poses(ctrl.target(neutral,WIDTH))['tool0']
        b.held_twist=None
        self.prev_cmd=np.zeros((1,6))
    def update(self,obs):
        super().update(obs)
        if self.plan is None:return
        t=obs['t'];now=np.array([[t]])
        pos,v,stamp,cross,dest,incoming=self.plan
        age=t-stamp;eta=cross-t
        track=np.zeros((1,11))
        if eta>.07 and age<.35 and np.linalg.norm(v[:2])<.65:
            dt=age+.07
            track=np.r_[pos+v*dt+[0,0,.020-4.905*dt*dt],v-[0,0,9.81*dt],dest,eta,age,1.][None,:]
            self.legacy_plan=np.array([[cross,np.clip(incoming,1.2,3.45)]])
        if self.legacy_plan is None:return
        b=self.b
        p,B,J=geom(obs['q'],b.ref);ref,_,Jr=geom(b.control.x[:6],b.ref)
        bundle=(p[None],B[None],ref[None],track,self.legacy_plan,now)
        data=st.observation(p[None],B[None],(J[:3]@obs['dq'])[None],ref[None],(Jr[:3]@b.control.v[:6])[None],track,self.legacy_plan,now,self.prev_cmd)
        self.bundle=bundle
        self.buf[1:]=self.buf[:-1].copy();self.buf[0]=data[0]
        return self.buf[list(st.LAGS)].flatten()
    def goal(self,raw):
        self.prev=np.tanh(raw);self.prev_cmd=self.prev[None]
        return st.command(*self.bundle,self.prev_cmd,1.3)[0]

