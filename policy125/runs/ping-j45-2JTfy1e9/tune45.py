"""Sim-only paired PPO from both120, identical seeds, penalties and actuator distribution."""
import os,math,json,time
import torch as t,learn
from limits import joint_limits
learn.ROBUST=True
learn.WEIGHT=.016
tag='j'+os.environ['J45']
with t.cuda.stream(t.cuda.Stream()):
    n=24576
    m=learn.net('both120.npz')
    opt=t.optim.Adam(m.parameters(),lr=1.6e-5,eps=1e-5,fused=True)
    env=learn.Batch(n,345310,setup=learn.configure('train',.016))
    a=env.env.arm.joint_acc
    assert (a==a.new_tensor(joint_limits(6))).all()
    print(tag, a[0],env.env.jerk_weight,env.env.penalty,env.env.arm.response.modes)
    start=time.monotonic()
    for k in range(1,65):
        opt.param_groups[0]['lr']=1.6e-5*(.60+.40*math.cos(math.pi*(k-1)/64))
        stats=learn.train.step(env,m,opt,mini=n*2)
        if k%4==0:print(json.dumps(dict(update=k,time=time.monotonic()-start,**stats)))
        if k in (32,64):
            name=tag+'u'+str(k)
            learn.train.write_policy(name+'.npz',m)
