"""Token features only, compatible with the pretrained temporal encoder."""
import numpy as np
LEAD=.115
GRAVITY=9.81
WIDTH=36
LAGS=(0,2,5,9,14,20,27,35)

def ops(x):
    if isinstance(x, np.ndarray):
        return np
    import torch
    return torch

def join(*xs):
    return ops(xs[0]).concatenate(xs, 1)

def local(B,x):
    return (B*x[:,:,None]).sum(1)

def nominal(now, plan, dz=0.):
    hit=plan[:,0:1]
    w=plan[:,1:2]
    period=(2*w/GRAVITY).clip(.30,.68)
    phase=(now+LEAD-hit-dz)/period
    # Keep following the last prediction through gaps in the camera stream.
    return phase-ops(phase).floor(phase),period

def observation(p,B,v,ref,rv,track,plan,now,previous):
    # 12 camera, 15 proprioception, 3 timing and 6 previous actions.
    m=ops(p)
    zero=p[:,2:3]*0
    dest=join(track[:,6:8],zero+.02)
    rel=join(local(B,track[:,:3]-p)*4,local(B,track[:,3:6]-v)/3,
             local(B,dest-p)*8,track[:,8:9]*2,track[:,9:10]*5,track[:,10:11])
    rel=m.where(track[:,10:11]>.5,rel,rel*0)
    phase,period=nominal(now,plan)
    phi=phase*(2*np.pi)
    return join(rel,local(B,-p)*8,B[:,2,:],local(B,v)*4,
                local(B,ref-p)*20,local(B,rv)*4,m.sin(phi),m.cos(phi),period*2,previous)


