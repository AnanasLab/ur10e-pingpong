"""Rally policy. One joint-position actor relative to the aligned pose."""
import numpy as np
from plate import Q, WIDTH, FACE, SHIFT, ctrl
from flight import Estimator
from tiny import evaltiny
import stroke as st

def forward(obs,params):
    return evaltiny(obs,params)[0]

class Player(Estimator):
    def __init__(self,neutral):
        super().__init__(neutral)
        self.trace=np.zeros((36,36),dtype=np.float32)
        self.tip=ctrl.poses(np.r_[neutral,ctrl.target(Q,WIDTH)[6]])['tool0']
        self.fixed=ctrl.target(Q,WIDTH)[6]
    def kinematics(self,q,dq):
        f=ctrl.poses(np.r_[q,self.fixed])
        T=f['tool0']
        R=T[:3,:3]@self.tip[:3,:3].T
        p=T[:3,3]+R@(FACE+SHIFT-self.tip[:3,3])
        J=ctrl.jac(f)
        w=J[3:]@dq
        return p-FACE-SHIFT,R@np.diag([-1.,-1.,1.]),J[:3]@dq+np.cross(w,p-f['tcp'][:3,3])
    def update(self,obs):
        super().update(obs)
        return self.encode(obs)

    def encode(self,obs):
        if self.plan is None:return
        t=obs['t']
        pos,v,stamp,cross,dest,incoming=self.plan
        age=t-stamp;eta=cross-t
        track=np.zeros((1,11))
        if eta>.07 and age<.35 and np.linalg.norm(v[:2])<.65:
            dt=age+.07
            track=np.r_[pos+v*dt+[0,0,.020-4.905*dt*dt],v-[0,0,9.81*dt],dest,eta,age,1.][None,:]
        p,B,pv=self.kinematics(obs['q'],obs['dq'])
        ref,_,rv=self.kinematics(obs['ref'],obs['dref'])
        plan=np.array([[cross,np.clip(incoming,1.2,3.45)]])
        frame=st.observation(p[None],B[None],pv[None],ref[None],rv[None],track,plan,np.array([[t]]),self.prev[None])
        self.trace[1:]=self.trace[:-1].copy();self.trace[0]=frame[0]
        joints=np.r_[(obs['q']-self.q0)*10,obs['dq']*3, (obs['ref']-obs['q'])*20]

        # Observed time-to-contact phase and latest prediction even if the ball
        # has left view. These are inputs to the learned head, not commands.
        timing=frame[0,27:29]
        forecast=np.clip(np.r_[dest/.065, v[:2]/.25, (incoming-2.4)/.6, age/.25],-3.,3.)
        return np.r_[self.trace[list(st.LAGS)].flatten(),joints,timing,forecast].astype(np.float32)

    def goal(self,raw):
        # Store the previous action only for the observation and the reward.
        self.prev=np.asarray(raw,dtype=float).copy()
        return self.q0+self.prev

