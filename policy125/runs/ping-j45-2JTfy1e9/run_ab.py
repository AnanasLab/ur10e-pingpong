"""2x2 warm start from hfirm32. Same draws, optimizer schedule and horizon."""
import torch as t, learn, sys, json, time, numpy as np
from pathlib import Path
def probe(model,name,n=1024,seed=42173,cap=10):
    for band in [1.,.9,.8]:
        learn.BAND=band
        init,x=learn.measure(model,n,seed,'field',cap)
        print(json.dumps(dict(tag=name,band=band,**learn.summary(x))),flush=True)
        np.savez_compressed(f'{name}-val{band}.npz',initial=init,x=x)
    learn.BAND=1.
def after(m,tag,**kwargs):
    if tag.endswith('40'):probe(m,tag)
if __name__=='__main__':
    learn.check=after
    with t.cuda.stream(t.cuda.Stream()):
        if 'start' in sys.argv:probe(learn.net('hfirm32.npz'),'hfirm32')
        for tag,r,w in [('both',True,.016),('dr',True,0.),('jerk',False,.016),('ctrl',False,0.)]:
            if tag not in sys.argv:continue
            learn.ROBUST=r;learn.WEIGHT=w
            print(json.dumps(dict(tag=tag,random=r,jerk=w,seed=762013)),flush=True)
            learn.learn(tag,.016,24576,40,lr=2.5e-5,seed=762013)
