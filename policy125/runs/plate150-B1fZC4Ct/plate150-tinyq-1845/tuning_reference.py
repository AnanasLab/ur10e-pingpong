"""Private simulation. Six actions are residual joint position targets in joint order."""
import numpy as np
from original150 import Player as Estimator, FACE, Q, WIDTH, ctrl
from tiny import evaltiny
import stroke as st
st.LEAD=.115

def forward(obs,params):
    return evaltiny(obs,params)[0]

class Player(Estimator):
    lead=.195
    gain=1.85
    follow=.54
    pitch=1.
    def __init__(self,neutral):
        super().__init__(neutral)
        self.trace=np.zeros((36,36),dtype=np.float32)
        self.tip=ctrl.poses(ctrl.target(neutral,WIDTH))['tool0']
        self.prim=np.zeros(3);self.base=np.zeros(3)
        self.filter=np.zeros(4)
        self.long=np.linalg.inv(self.J[np.ix_([1,2,4],[1,2,3])])
        self.side=np.linalg.inv(self.J[np.ix_([0,3],[4,5])])
        self.fixed=ctrl.target(Q,WIDTH)[6]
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
        return np.r_[self.trace[list(st.LAGS)].flatten(),joints].astype(np.float32)
    def goal(self,raw):
        # q1..q3 have two filtered stages. q4 follows a fast arc about the aligned pose.
        self.prev=.60*self.prev+.40*np.tanh(raw)
        da=self.scales*self.prev
        target=np.clip(.88*self.dest,-.085,.085)
        n=np.clip(-.46*self.dest-.17*self.vxy,-.078,.078)
        self.filter+=.25*(np.r_[target,n]-self.filter)
        x,y,nx,ny=self.filter
        prox=np.zeros(3)
        prox[0]=.18*x/self.J[0,0]
        # Slow repositioning, including a pitch correction with no change in strike height.
        yz=self.long@(np.array([self.follow*y,0.,self.pitch*ny])-self.J[[1,2,4],0]*prox[0])
        prox[1:]=yz[:2]
        self.prim+=.16*(prox+da[:3]-self.prim)
        self.base+=.15*(self.prim-self.base)
        q=np.zeros(6);q[:3]=self.base
        period=np.clip(2*self.incoming/9.81,.32,.6)
        amp=np.clip((2.47-.85*self.incoming)/1.85,.075,.33)
        wave=.005+self.gain*.11*amp*np.sin(2*np.pi*(self.lead-self.eta)/period)
        q[3]=(wave-self.J[2,:3]@q[:3])/self.J[2,3]+da[3]
        q[4:]=self.side@(np.array([x,nx])-self.J[[0,3],:4]@q[:4])+da[4:]
        return np.clip(self.q0+q,ctrl.MIN[:6],ctrl.MAX[:6])

