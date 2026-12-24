"""Repeat the 40..120 schedule of longer.py, including the original LR horizon."""
import learn,torch as t,json,time,math,sys
from run_ab import probe
key=sys.argv[1]
learn.ROBUST=key in ('both','dr')
learn.WEIGHT=.016 if key in ('both','jerk') else 0.
with t.cuda.stream(t.cuda.Stream()):
    n=24576
    m=learn.net(key+'40.npz')
    opt=t.optim.Adam(m.parameters(),lr=2e-5,eps=1e-5,fused=True)
    env=learn.Batch(n,852199,setup=learn.configure('train',.016))
    start=time.monotonic()
    for k in range(1,81):
        opt.param_groups[0]['lr']=2.e-5*(.60+.40*math.cos(math.pi*(k-1)/120))
        stats=learn.train.step(env,m,opt,mini=n*2)
        if k%8==0:print(json.dumps(dict(update=k+40,time=time.monotonic()-start,**stats)))
        if k%40==0:
            tag=key+str(k+40)
            learn.train.write_policy(tag+'.npz',m)
            probe(m,tag)
