"""Predict through a queue of absolute targets before planning the next stroke."""
from collections import deque
from types import SimpleNamespace
from wristlift import Loft,triangular,track,ctrl,DT,P,tool,directions,position,detect
import numpy as np

def forward(q,dq,pending):
    # Model the host joint servo. Guard and collisions remain entirely in Env.
    q=q.copy();v=dq.copy()
    for target in pending:
        v_goal=ctrl.approach(target-q,ctrl.SPEED[0],ctrl.BRAKE[0])
        dv=v_goal-v
        v=v+dv/max(1.,np.max(abs(dv)/(ctrl.ACC[0]*DT)))
        q=q+DT*v
    return q,v

class Anticipate(Loft):
    def __init__(self,ticks=9,**kw):
        self.ticks=ticks
        super().__init__(**kw)
    def reset(self):
        super().reset()
        self.pending=None
        self.path=[]
    def policy(self,o):
        now=o['time']
        if self.pending is None:
            self.pending=deque([o['q'].copy() for _ in range(self.ticks)],maxlen=self.ticks)
        if o['image'] is not None:
            t=now-o['image_age']
            if t>self.last+.0001:
                self.last=t
                a=detect(o['image']) if o['image'].ndim>1 else o['image']
                self.take(t,position(*directions(o['q_image']),a,self.cal)[0],now)
        q,v=forward(o['q'],o['dq'],self.pending)
        fire=now+self.ticks*DT
        start=dict(o,q=q,dq=v)
        c=SimpleNamespace(frames=ctrl.poses(ctrl.target(q,o['gripper_width'])))
        d=tool(c)-P
        # The next packet acts over [fire, fire+DT].
        phi=(fire+DT-self.end+self.phase)/self.T
        f,g=triangular(phi)
        vz=self.amp*self.V*f+4*(self.V*self.T*g-d[2])
        if fire<.142:
            vz=min(.175,(fire+DT-.031)*1.84)
        xy=self.xy+np.clip(fire-self.txy+.065,.08,.40)*self.vxy
        speed=np.clip((xy*.84-d[:2])*6+.28*self.vxy,-.19,.19)
        self.tilt=np.clip(-self.kp*xy-self.kv*self.vxy,-.066,.066)
        self.logs.append([now,self.end,self.V,vz,d[2],self.last,self.txy,*self.vxy])
        u=track(c,start,speed,vz,self.tilt)
        self.path.append(np.r_[fire,q,v])
        self.pending.append(u.copy())
        return u,.0285
