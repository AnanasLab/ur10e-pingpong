import torch as t
from torch import nn
import numpy as np
from stroke import WIDTH,LAGS


class Tiny(nn.Module):
    # One causal block. Only the last token's query is needed by the policy.
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(WIDTH,32)
        self.pos=nn.Parameter(t.randn(1,len(LAGS),32)*.05)
        self.q=nn.Linear(32,32)
        self.kv=nn.Linear(32,64)
        self.proj=nn.Linear(32,32)
        self.norm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.Tanh(),nn.Linear(64,32))

    def forward(self,x):
        u=x.view(-1,len(LAGS),WIDTH)
        tokens=self.embed(u)+self.pos
        now=tokens[:,0]
        q=self.q(now).view(-1,1,2,16)
        k,v=self.kv(tokens).view(-1,len(LAGS),2,2,16).unbind(2)
        weights=((q*k).sum(-1)*.25).softmax(1)
        h=self.norm(now+self.proj((weights[...,None]*v).sum(1).flatten(1)))
        return t.cat([u[:,0],h+self.ff(h)],1)




class GaussianHead(nn.Module):
    """Direct joint-position means with learned exploration variances."""
    def __init__(self):
        super().__init__()
        self.actor=nn.Linear(154,6)
        self.value=nn.Linear(154,1)
        self.log_std=nn.Parameter(t.full((6,),float(np.log(.005))))
        nn.init.orthogonal_(self.actor.weight,gain=.01)
        nn.init.orthogonal_(self.value.weight,gain=1.)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.value.bias)
    def forward(self,x):
        return t.cat([self.actor(x),self.value(x)],1)

class JointTiny(nn.Sequential):
    def __init__(self):
        super().__init__(Tiny(), nn.Linear(68,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),GaussianHead())
        self.cross=nn.Parameter(t.zeros(6,2))
    def forward(self,x):
        h=self[0](x[:,:288].contiguous())
        h=self[4](self[3](self[2](self[1](h))))
        y=self[5](t.cat([h,x[:,288:]],1))
        phase_speed=x[:,306:308]*x[:,312:313]
        return t.cat([y[:,:6]+phase_speed@self.cross.T,y[:,6:]],1)

