"""Reaction wrench about the base mounting plane, and acceleration of the striking point.
Training only. Derivatives use observed joint rates at 125 Hz, without differentiating policy inputs.
"""
from pathlib import Path
import numpy as np
import torch as t
from arm import D, mv
def cross(x,y):return t.linalg.cross(x,y,dim=-1)
def apply(A,x):return (A@x[...,None]).squeeze(-1)
class Loads:
    def __init__(self,arm):
        def new(x):return t.as_tensor(x,device=arm.q.device,dtype=arm.q.dtype)
        with np.load(Path(__file__).with_name('rigid.npz')) as w:
            self.mass=new(w['mass'])[None,:,None]
            self.com=new(w['com'])[None]
            self.I=new(w['I'])[None]
        self.g=new([[0,0,9.81]])
        self.prev=arm.q.new_zeros((len(arm.q),15))
        self.static=self.state(arm.fk(arm.q0[None]),arm.q0[None]*0)[1]
        self.stats=arm.q.new_zeros((len(arm.q),2,5))
    def state(self,F,dq):
        R,O=F[6:8]
        pos=O+apply(R,self.com)
        rate=F[2][:,3:].transpose(1,2)*dq[:,:,None]
        omega=t.cumsum(rate,1)
        v=t.cumsum(cross(O,rate),1)+cross(omega,pos)
        P=self.mass*v
        H=cross(pos,P)+apply(R,apply(self.I,apply(R.transpose(-1,-2),omega)))
        gravity=cross((self.mass*pos).sum(1),self.g)
        twist=mv(F[2],dq)
        tip=twist[:,:3]
        tcp=tip+cross(twist[:,3:],F[4])
        return t.cat([P.sum(1),H.sum(1),tip,tcp],1),gravity
    def advance(self,F,dq,sub):
        s,g=self.state(F,dq)
        delta=(s-self.prev[:,:12])/D
        delta[:,3:6]+=g-self.static
        jerk=(delta[:,6:9]-self.prev[:,12:])/D
        self.prev.copy_(t.cat([s,delta[:,6:9]],1))
        self.stats[:,sub].copy_(t.cat([delta,jerk],1).view(-1,5,3).square().sum(2))
    def reset(self,done):
        self.prev.masked_fill_(done,0.)
    def cost(self):
        z=self.stats.mean(1)
        return (z[:,0:1]/(15**2)+z[:,1:2]/(12**2)+z[:,2:3]/(3**2))/3
if __name__=='__main__':
    from arm import Arm
    w=np.load('rigid.npz')
    q,v,a=[t.tensor(w[k],device='cuda',dtype=t.float64) for k in ('q','v','a')]
    arm=Arm(len(q),'cuda')
    import json
    cfg=json.loads(Path('arm.json').read_text())
    arm.q=q
    arm.L,arm.q0,arm.axes,arm.zero,arm.off,arm.wrist=[t.tensor(cfg[k],device=q.device,dtype=q.dtype) for k in ('links','q','axes','zero','offset','wrist')]
    arm.fixed=arm.L[1:7,:3,:3]
    x,y,z=arm.axes.unbind(1);o=x*0
    S=t.stack((o,-z,y,z,o,-x,-y,x,o),1).reshape(6,3,3)
    arm.sn=arm.fixed@S; arm.cs=arm.sn@S
    obj=Loads(arm)
    def moment(dt):return obj.state(arm.fk(q+v*dt+a*(.5*dt**2)),v+dt*a)
    h=1e-5
    pred=((moment(h)[0]-moment(-h)[0])/(2*h))[:,:6]
    pred[:,3:6]+=moment(0)[1]-obj.static
    err=pred.cpu().numpy()-w['expected']
    print('base wrench error vs MuJoCo',np.abs(err).max(0),abs(err).mean(0))
    assert abs(err).max()<.001
