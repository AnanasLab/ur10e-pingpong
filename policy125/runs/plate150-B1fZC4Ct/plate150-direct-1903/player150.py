"""Private simulator only. One joint-position actor relative to the aligned pose."""
import numpy as np
from winter150 import Q, WIDTH, FACE, ctrl
from flight import Estimator
from tiny import evaltiny
import stroke as st

def forward(obs,params):
    return evaltiny(obs,params)[0]

class Player(Estimator):
    # Units per normalized action, radians. Filters are independent per joint.
    scales=np.array([.032,.024,.065,.150,.180,.087])
    def __init__(self,neutral):
        super().__init__(neutral)
        self.trace=np.zeros((36,36),dtype=np.float32)
        self.tip=ctrl.poses(ctrl.target(neutral,WIDTH))['tool0']
        self.prim=np.zeros(3);self.target_delta=np.zeros(6)
        self.fixed=ctrl.target(Q,WIDTH)[6]
    def kinematics(self,q,dq):
        f=ctrl.poses(np.r_[q,self.fixed])
        T=f['tool0']
        R=T[:3,:3]@self.tip[:3,:3].T
        p=T[:3,3]+R@(FACE-self.tip[:3,3])
        J=ctrl.jac(f)
        w=J[3:]@dq
        return p-FACE,R@np.diag([-1.,-1.,1.]),J[:3]@dq+np.cross(w,p-f['tcp'][:3,3])
    def update(self,obs):
        super().update(obs)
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
        self.prev=np.tanh(raw)
        command=self.scales*self.prev
        # Preserve the slow filter for the three higher-inertia joints.
        self.prim+=.16*(command[:3]-self.prim)
        self.target_delta[:3]+=.14*(self.prim-self.target_delta[:3])
        self.target_delta[3:]+=.5*(command[3:]-self.target_delta[3:])
        return np.clip(self.q0+self.target_delta,ctrl.MIN[:6],ctrl.MAX[:6])

