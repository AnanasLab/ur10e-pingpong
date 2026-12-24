"""Streaming ballistic ray filter. Times in seconds, positions in world metres."""
import numpy as np
from collections import deque
G=np.array([0.,0.,-9.81])
def arrays(rays):
    t,j,o,u=map(np.asarray,zip(*rays))
    M=np.eye(3)-u[:,:,None]*u[:,None,:]
    return t,j,o,M
def fit(data,dt,prior=False):
    t,j,o,M=data
    h=(t+dt[j]-t[0])[:,None]
    A=np.concatenate([M,M*h[:,:,None]],axis=2).reshape(-1,6)
    y=(M@(o-.5*h*h*G)[:,:,None]).reshape(-1)
    base=np.repeat(np.where(j==0,0.6,1.) if len(set(j))==3 else np.ones(len(j)),3); w=base
    reg=np.diag([0,0,0,.022,.022,.003])**2 if prior else np.zeros((6,6))
    for _ in range(5):
        At=A.T*w
        x=np.linalg.solve(At@A+reg,At@y)
        err=(A@x-y).reshape(-1,3)
        w=base*np.repeat(1/np.sqrt(1+(err**2).sum(1)/.005**2),3)
    return x,err

class Ballistic:
    def __init__(self,delta,origin):
        self.delta=np.asarray(delta)
        self.origin=origin
        self.buf=deque()
        self.start=None
        self.low=None
        self.plan=None
        self.flight=0
    def push(self,rays,hit):
        # Original triangulated points locate the reversal only.
        # Single-camera rays still contribute after the reversal.
        self.buf.extend(rays)
        if hit is not None:
            t,p,down=hit
            if self.low is not None and t-self.low[0]>.12:self.low=None
            if down and (self.start is None or t-self.start>.2):
                if (self.low is None or p[2]<self.low[1]) and p[2]<self.origin[2]+.12:
                    self.low=(t,p[2])
                elif self.low is not None and t-self.low[0]>.025 and p[2]-self.low[1]>.025:
                    self.start=self.low[0]
                    self.flight+=1
                    self.low=None
                    self.plan=None
        if not self.buf:return self.plan
        now=self.buf[-1][0]
        while self.buf and self.buf[0][0]<now-.65:self.buf.popleft()
        if self.start is None or not rays:return self.plan
        use=[r for r in self.buf if r[0]+self.delta[r[1]]>self.start+.009]
        if len(use)<5 or len({r[1] for r in use})<2 or use[-1][0]-use[0][0]<.032:return self.plan
        x,_=fit(arrays(use),self.delta,True)
        p=x[:3]-self.origin-[0,0,.020]
        v=x[3:]
        speed=np.sqrt(max(0,v[2]**2+19.62*p[2]))
        eta=(v[2]+speed)/9.81
        if speed>.65 and eta>0:
            stamp=max(r[0]+self.delta[r[1]] for r in use)
            h=stamp-use[0][0]
            self.plan=(p+v*h+.5*G*h*h,v+G*h,stamp,use[0][0]+eta,p[:2]+eta*v[:2],speed)
        return self.plan

