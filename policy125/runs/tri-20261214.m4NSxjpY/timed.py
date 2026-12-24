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
    def __init__(self,ticks=9,partial=0.,early=True,**kw):
        self.ticks=ticks;self.partial=partial;self.early=early
        super().__init__(**kw)
    def reset(self):
        super().reset()
        self.pending=None
        self.path=[];self.buffer={};self.used=[]
        if self.early:self.T=.293;self.V=.148
    def take(self,t,x,now):
        super().take(t,x,now)
        # An early, provisional phase update prevents missing the upswing of a short flight.
        if (self.early and self.up is not None and len(self.history)-self.up==3
            and self.history[-1][0]==t and self.lastRise<.99):
            pts=self.history[-3:]
            times=np.array([p[0] for p in pts])-t
            h=np.array([p[1][2]-.02 for p in pts])+.5*9.81*times**2
            vz=(h[-1]-h[0])/(-times[0])
            w=np.sqrt(max(0,vz*vz+19.62*(h.mean()-vz*times.mean())))
            if 1.<w<2.1 and abs(t+(vz-w)/9.81-self.lastRise)<.045:
                self.T=2*w/9.81;self.end=t+(vz+w)/9.81
                self.V=min(self.amax*self.T*.25,(np.sqrt(19.62*self.height)-self.ec*w)/1.93)
    def policy(self,o):
        now=o['time']
        if self.pending is None:
            self.pending=deque([o['q'].copy() for _ in range(self.ticks)],maxlen=self.ticks)
        # A single stamped observation or zero or more frames received since the last call.
        if 'frames' in o:
            fresh=o['frames']
        elif o.get('image') is not None:
            t=o.get('image_timestamp')
            if t is None:t=now-o['image_age']
            fresh=[(t,o['q_image'],o['image'])]
        else:
            fresh=[]
        for t,q_image,rgb in fresh:
            if not np.isfinite(t) or t>now+1.e-9:
                raise ValueError('Exposure and telemetry need a common monotonic clock')
            if t>self.last+.0001:
                self.buffer.setdefault(t,(now,q_image,rgb))
        while self.buffer:
            t=min(self.buffer)
            arrived,q_image,rgb=self.buffer[t]
            # With 60 Hz sampled on a 125 Hz grid the longest regular interval is 24 ms.
            # Wait only for a missing reading, and give up if the packet was really lost.
            if ('frames' in o and self.last>=0 and t-self.last>.025 and now-arrived<.032-1.e-9):
                break
            self.buffer.pop(t);self.last=t;self.used.append([now,t])
            a=detect(rgb) if rgb.ndim>1 else rgb
            self.take(t,position(*directions(q_image),a,self.cal)[0],now)
        if hasattr(self,"after_observations"):self.after_observations(now)
        q,v=forward(o['q']+self.partial*o['dq'],o['dq'],self.pending)
        fire=now+self.partial+self.ticks*DT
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
