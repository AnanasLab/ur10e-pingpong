"""Frozen sampling plan. Controller never imports this module."""
import numpy as np
from channel import jitter
SEED=418237
N=48

def release(i):
    gen=np.random.default_rng([SEED,i,11])
    angle=gen.uniform(-np.pi,np.pi,3)
    xy=np.stack([np.cos(angle),np.sin(angle)],axis=1)*np.sqrt(gen.random(3))[:,None]*np.array([.024,.135,5])[:,None]
    return np.r_[SEED,i,0,0,xy[0],gen.uniform(.09,.12),xy[1],gen.uniform(-.065,.065),xy[2],0.]

def schedules(i,kind):
    if kind=='fixed':
        return jitter(70,0,0),jitter(70,0,0),70,70
    assert kind=='random'
    gen=np.random.default_rng([SEED,i,22])
    base_cam=gen.uniform(55.,85.)
    base_cmd=int(gen.choice([54,62,70,78,86]))
    # Quantize the random offsets to the servo grid. Packet arrival can be out of order.
    return (jitter(base_cam,25,[SEED,i,33]),jitter(base_cmd,8,[SEED,i,44],8),base_cam,base_cmd)
