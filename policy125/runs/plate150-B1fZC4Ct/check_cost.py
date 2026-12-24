"""Finite difference, reset isolation, sampled response ranges and the actual PPO reward."""
import torch as t
from fast import Fast
from arm import D
import stroke
stroke.configure(3., True, e=.78)
stroke.LEAD=.115
t.manual_seed(733)
n=64
e=Fast(n,'cpu')
s=e.arm.response
assert (s.mix.sum(-1)-1.).abs().max()<1.e-6
s.modes='random'
mask=t.ones((n,1),dtype=t.bool)
s.sample(mask,e.params[:,5:6])
wb,zd=s.params.unbind(-1)
assert ((wb>=.78)&(wb<=1.12)&(zd>=.92)&(zd<=1.08)).all()
assert (wb==1).any() and (wb<.86).any() and (wb>1).any()
p=s.params.clone()
mask[::2]=False
s.sample(mask,e.params[:,5:6])
assert t.equal(p[::2],s.params[::2])
assert (p[1::2]!=s.params[1::2]).any()
q=e.arm.q0+.002
v=t.zeros_like(e.arm.q)
new,v=s.step(q.expand_as(v),v)
new,v=s.step(q.expand_as(v),v)
assert v.abs().max()>0
e.arm.reset(mask)
assert not s.rel[1::2].any() and s.rel[::2].abs().max()>0
print('per-episode response and independent reset OK')
obj=e.loads
F=e.arm.fk(e.arm.q)
joint=t.randn((n,6))*.003
for k in (1,2,3):
    obj.advance(F,k*joint,0)
    if k==1:assert obj.stats[:,0,4].max()>0
    if k>=2:assert obj.stats[:,0,4].max()<1e-5
obj.reset(mask)
assert not obj.prev[1::2].any() and obj.prev[::2].abs().max()>0
print('constant acceleration gives no sustained jerk and state resets OK')
def reward(lam):
    t.manual_seed(235)
    w=Fast(n,'cpu')
    w.penalty=.016
    w.height_tracking=1.5
    w.jerk_weight=lam
    rows=[]
    for i in range(52):
        _,r,done,*_=w.step(t.full((n,6),.2))
        rows.append(t.cat([r,w.jcost,w.did_start.float()],1))
    return t.stack(rows)
a=reward(0);b=reward(.016)
assert t.equal(a[:,:,1:],b[:,:,1:])
assert b[:,:,1].sum()>0 and not b[:,:,1][b[:,:,2]==0].any()
assert t.allclose(a[:,:,0]-.016*a[:,:,1],b[:,:,0],atol=1.e-7)
print('reward delta and start gate OK')
