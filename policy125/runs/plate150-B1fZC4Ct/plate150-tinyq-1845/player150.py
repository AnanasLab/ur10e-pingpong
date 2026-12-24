"""Private simulation. Six actions are residual joint position targets in joint order."""
import numpy as np
from original150 import Player as Estimator, FACE, Q, WIDTH, ctrl
from tiny import evaltiny
import stroke as st
st.LEAD=.115

def forward(obs,params):
    return evaltiny(obs,params)[0]

class Player(Estimator):
    # Frozen successful wrist trajectory supplies the initial q reference. Its
    # prediction receives the same delayed packets. PPO outputs only joint angles.
    from arc150 import Player as Reference
    with np.load(__import__('pathlib').Path(__file__).with_name('post.npz')) as w:
        nominal=list(w.values())
    scales=np.deg2rad([1.5,1.0,2.4,4.,4.,2.8])
    def __init__(self,neutral):
        super().__init__(neutral)
        self.trace=np.zeros((36,36),dtype=np.float32)
        self.tip=ctrl.poses(ctrl.target(neutral,WIDTH))['tool0']
        self.prim=np.zeros(3);self.offset=np.zeros(6)
        self.fixed=ctrl.target(Q,WIDTH)[6]
        self.reference=self.Reference(neutral)
        self.scales=np.deg2rad([1.7,1.1,2.4,5.5,4.,3.])
    def kinematics(self,q,dq):
        f=ctrl.poses(np.r_[q,self.fixed])
        T=f['tool0']
        R=T[:3,:3]@self.tip[:3,:3].T
        p=T[:3,3]+R@(FACE-self.tip[:3,3])
        J=ctrl.jac(f)
        w=J[3:]@dq
        return p-FACE,R@np.diag([-1.,-1.,1.]),J[:3]@dq+np.cross(w,p-f['tcp'][:3,3])
    def update(self,obs):
        self.nominal_obs=super().update(obs)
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
        return np.r_[self.trace[list(st.LAGS)].flatten(),joints].astype(np.float32)
    def goal(self,raw):
        from original150 import forward as arc_forward
        p=self.reference
        p.dest=self.dest;p.vxy=self.vxy;p.incoming=self.incoming;p.eta=self.eta
        # Nominal policy expects its own action history in the last six entries per frame.
        self.history[-1][-6:]=p.prev
        state=np.concatenate([self.history[max(-len(self.history),-d-1)] for d in (0,3,8,15)]).astype('float32')
        qref=p.goal(arc_forward(state,self.nominal)[:6])
        # Filter residual positions, never freeze any joint or disable the brake.
        self.prev=np.tanh(raw)
        da=self.scales*self.prev
        self.prim+=.16*(da[:3]-self.prim)
        self.offset[:3]+=.14*(self.prim-self.offset[:3])
        self.offset[3:]+=.34*(da[3:]-self.offset[3:])
        return np.clip(qref+self.offset,ctrl.MIN[:6],ctrl.MAX[:6])

