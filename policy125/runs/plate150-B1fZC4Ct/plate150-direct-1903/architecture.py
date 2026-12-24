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




class JointTiny(nn.Sequential):
    def __init__(self):
        super().__init__(Tiny(), nn.Linear(68,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(154,7))
        # Initialise the trainable joint head once. No external swing or teacher.
        nn.init.zeros_(self[5].weight)
        nn.init.zeros_(self[5].bias)
        with t.no_grad():
            W=self[5].weight
            # Initial J4 timing from the existing observation phase. Initialise
            # lateral catch via ~0.38 m/rad J5 and x tilt via J6 (~ -1 rad/rad).
            W[3,146]=-0.48
            W[3,147]=-0.44
            W[4,148]=0.70
            W[5,148]=0.32
            W[5,150]=0.45
    def forward(self,x):
        h=self[0](x[:,:288].contiguous())
        h=self[4](self[3](self[2](self[1](h))))
        return self[5](t.cat([h,x[:,288:]],1))
def pretrained(path):
    model=JointTiny()
    with np.load(path) as old:
        expected={k for k in model.state_dict() if not k.startswith('5.')}
        assert expected==set(old.files)-{'5.weight','5.bias'}
        trunk={k:t.tensor(old[k]) for k in expected}
        missing,extra=model.load_state_dict(trunk,strict=False)
        assert not extra and set(missing)=={'5.weight','5.bias'}
        assert all(t.equal(model.state_dict()[k],v) for k,v in trunk.items())
    return model

