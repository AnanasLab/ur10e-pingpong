"""Causal update using only past right and wrist rays and completed predictions."""
from correct import Ballistic as Calibrated
import numpy as np
from collections import deque

def locate(rays,rough):
    rr=[r for r in rays if abs(r[0]-rough)<.137]
    if len(rr)<10:return
    t,j,o,u=map(np.asarray,zip(*rr))
    ix=j==2
    if sum(ix)<6 or sum(~ix)<3:return
    # Right-camera elevation reverses at impact.
    tr=t[ix];z=u[ix,2]
    low=tr[z.argmin()]
    if abs(low-rough)>.065:return
    pre=tr<low-.012;post=tr>low+.012
    if min(sum(pre),sum(post))<2:return
    p,q=[np.polyfit(tr[m]-low,z[m],1) for m in (pre,post)]
    if p[0]>=0 or q[0]<=0:return
    at=low+(q[1]-p[1])/(p[0]-q[0])
    h=t-at
    P=np.eye(3)-u[:,:,None]*u[:,None,:]
    A=np.concatenate((P,P*np.minimum(0,h)[:,None,None],P*np.maximum(0,h)[:,None,None]),2).reshape(-1,9)
    y=(P@(o+np.outer(4.905*h*h,[0.,0.,1.]))[:,:,None]).reshape(-1)
    w=np.ones(len(y));reg=np.diag([0.]*3+[.012,.012,0.]*2)**2
    for _ in range(5):
        B=A.T*w
        x=np.linalg.solve(B@A+reg+1.e-12*np.eye(9),B@y)
        e=np.linalg.norm((A@x-y).reshape(-1,3),axis=1)
        w=np.repeat(1/(1+(e/.005)**2),3)
    if x[5]<0<x[8] and np.median(e)<.006 and sum((e<.012)&(j==0))>=3:
        return at,x[:2]

class Ballistic(Calibrated):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.rays=deque(maxlen=130)
        self.forecasts=deque(maxlen=75)
        self.biases=deque(maxlen=16)
        self.laststart=None
        self.updates=0
        self.candidate=None
        self.emitted=None
    def push(self,rays,hit):
        for t,j,o,u in rays:
            if j!=1:self.rays.append((t+self.delta[j],j,o,u))
        p=super().push(rays,hit)
        if p is self.candidate:return self.emitted
        self.candidate=p
        if p is None:
            self.emitted=None
            return
        pos,v,stamp,cross,dest,speed=p
        if self.start!=self.laststart and stamp-self.start>.132:
            self.laststart=self.start
            past=[r for r in self.forecasts if .13<self.start-r[0]<.25 and abs(r[1]-self.start)<.08]
            if past:
                estimate=locate(self.rays,self.start)
                if estimate is not None:
                    at,xy=estimate
                    self.biases.append(np.median([r[2] for r in past],axis=0)-xy+self.origin[:2])
                    self.updates+=1
        # Robust consensus over recent predictions for this flight only.
        recent=[r[2] for r in self.forecasts if r[0]>self.start and 0<stamp-r[0]<.24 and abs(r[1]-cross)<.08]
        self.forecasts.append((stamp,cross,dest.copy()))
        if len(recent)>=3:
            center=np.median(recent,axis=0)
            d=dest-center
            trust=1/(1+(np.linalg.norm(d)/.035)**4)
            dest=center+trust*d
        if self.biases:
            bias=np.median(self.biases,axis=0)
            bias=bias/(1+(np.linalg.norm(bias)/.012)**2)
            dest=dest-bias*len(self.biases)/(len(self.biases)+3)
        self.emitted=(pos,v,stamp,cross,dest,speed)
        return self.emitted

