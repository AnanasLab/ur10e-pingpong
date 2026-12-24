"""Time-stamped ball tracking and passive-first-bounce gate. No policy weights."""
import numpy as np
from winter150 import FACE

class Estimator:
    def __init__(self,neutral):
        self.q0=neutral.copy()
        self.frames=[]
        self.flight=0
        self.last=None
        self.falling=False
        self.last_rise=-1.
        self.prev=np.zeros(6)
        self.plan=None
    def update(self,obs):
        for packet in obs['updates']:
            hit=packet['ball']
            if hit is None:continue
            t,p,down=hit
            p=p-FACE-[0,0,.020]
            if self.last is not None:
                dt=t-self.last[0]
                if dt<=0:continue
                dz=p[2]-self.last[1][2]
                if dt<.085 and dz<-.012 and dz/dt<-.45:self.falling=True
                if (self.falling and down and .007<dt<.066 and dz>.010 and dz/dt>.6
                    and t-self.last_rise>.17 and -.09<p[2]<.19):
                    self.flight+=1
                    self.falling=False
                    self.last_rise=t
                    self.frames=[self.last] if self.last[1][2]<.11 else []
            self.last=(t,p)
            if self.flight:
                self.frames.append((t,p))
                if len(self.frames)>=2:self.fit(t)
    def fit(self,t):
        pts=self.frames[-10:]
        dt=np.array([p[0]-t for p in pts])
        y=np.stack([p[1] for p in pts])
        y[:,2]+=4.905*dt**2
        w=dt-dt.mean()
        v=w@y/max(w@w,1.e-7)
        p=y.mean(0)-v*dt.mean()
        speed=np.sqrt(max(0,v[2]**2+19.62*p[2]))
        eta=(v[2]+speed)/9.81
        if speed<.65 or eta<-.02 or eta>.75:return
        self.plan=(p,v,t,t+eta,p[:2]+eta*v[:2],speed)

