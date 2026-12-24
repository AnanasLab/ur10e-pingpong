"""Simulation-only plate planner. Separate follow motion and the strike."""
from original150 import Player as PolicyState,forward,local_map,Q,WIDTH,FACE,ctrl
import numpy as np

class Player(PolicyState):
    mode='wrist'
    lead=.20
    gain=2.
    follow=.30
    def __init__(self,neutral):
        super().__init__(neutral)
        self.slow=np.zeros(4)
        self.mid=0.
        # Local kinematics: lateral aim, pitch and roll. Y centring via slow elbow only.
        self.m56=np.linalg.inv(self.J[np.ix_([0,3],[4,5])])
    def goal(self,raw):
        if self.mode=='old':return super().goal(raw)
        a=.72*self.prev+.28*np.tanh(raw)
        self.prev=a
        aim=np.clip(.75*self.dest+.030*a[:2],-.072,.072)
        normal=np.clip(-.45*self.dest-.16*self.vxy+.052*a[3:5],-.083,.083)
        period=np.clip(2*self.incoming/9.81,.32,.6)
        phase=2*np.pi*(self.lead-self.eta-.072*a[5])/period
        amp=np.clip((2.47-.85*self.incoming)/1.85,.075,.33)
        z=.005+self.gain*np.clip(.11*amp+.022*a[2],.002,.048)*np.sin(phase)
        # Angles are relative to the pose after visual alignment.
        q=np.zeros(6)
        self.slow+=.24*(np.r_[aim,normal]-self.slow)
        self.mid+=.095*(self.slow[1]-self.mid)
        q[2]=self.follow*self.mid/self.J[1,2]
        q[3]=(z+self.slow[3]*self.J[2,3]/self.J[4,3]-self.J[2,2]*q[2])/self.J[2,3]
        q[4:]=self.m56@(self.slow[[0,2]]-self.J[[0,3],:4]@q[:4])
        return np.clip(self.q0+q,ctrl.MIN[:6],ctrl.MAX[:6])

