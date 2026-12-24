"""Diagnostic at fixed band. Scan action biases within existing policy action range, not servo limits."""
import numpy as np, torch as t, fast, learn
from train import Batch
from itertools import product
class Bias:
 def __init__(self,m,table):
    self.m=m
    self.t=table
 def __call__(self,x):
    y=self.m(x)
    y[:,2]+=self.t[:,0]
    y[:,5]+=self.t[:,1]
    return y
orig=learn.configure
def setup(name,p):
    base=orig(name,p)
    def f(env):
        base(env)
        for x in (env.params,env.grip,env.body):
            x.copy_(fast.repeat(x))
        resp=env.arm.response
        resp.mix.copy_(fast.repeat(resp.mix))
    return f
learn.configure=setup
with t.cuda.stream(t.cuda.Stream()):
 choices=list(product([-.8,0.,.5,1.5,4.],np.arange(-2,1.01,.15)))
 k=96;n=k*len(choices)
 fast.repeat=lambda x:x[:k].repeat(len(choices),*([1]*(x.ndim-1)))
 m=Bias(learn.net('both40.npz'),t.tensor(choices,device='cuda',dtype=t.float32).repeat_interleave(k,0))
 for band in [.8,.9]:
    learn.BAND=band
    init,x=learn.measure(m,n,553418,'field',cap=15)
    assert (init.reshape(-1,k,39)==init[:k]).all()
    for c,y in zip(choices,x.reshape(len(choices),k,-1)):
        z=y[:,30]
        print(band,*np.round(c,2),int((y[:,0]>=15).sum()),int(((y[:,0]>=15)&(abs(z-.30)<=.05)).sum()),round(np.median(z),4),round(y[:,0].mean(),2))
