"""Shared NumPy / PyTorch stroke planner. All vectors batched. SI. No simulator state."""
import numpy as np

# Frame origin is the centre of the rubber. +u tool X, +v tool Z, +n minus tool Y.
# Convention R[...,world_axis,local_axis]. Action 5 shifts the peak in seconds.
LATENCY = .070
LEAD = LATENCY
# Isolated simulation knobs. Defaults are those of the preceding checkpoint.
CAP=.25
RISE=2.
SLOPE=.48
ACC=3.
NOMINAL_E=.90
GAIN=.085
def configure(acc=3.,wide=False,e=.78,gain=.085):
    global ACC,CAP,RISE,SLOPE,NOMINAL_E,GAIN
    ACC=acc
    CAP,RISE,SLOPE=(.37*1.5,3.2*1.5,.80*1.5) if wide else (.25,2.,.48)
    NOMINAL_E=e
    GAIN=gain
GRAVITY = 9.81
APEX = .30
WIDTH = 36
ACTIONS = 6
LAGS = (0, 2, 5, 9, 14, 20, 27, 35)

def ops(x):
    if isinstance(x, np.ndarray):
        return np
    import torch
    return torch

def join(*xs):
    return ops(xs[0]).concatenate(xs, 1)

def local(B,x):
    return (B*x[:,:,None]).sum(1)

def world(B,x):
    return (B*x[:,None,:]).sum(2)

def basis(R):
    return ops(R).stack([R[:,:,0], R[:,:,2], -R[:,:,1]],2)

def timing(old, observed, zvel, eta, now):
    # zvel is a forecast at now+70 ms. No use of release height or impact labels here.
    incoming=(GRAVITY*(eta-LATENCY)-zvel).clip(1.20,3.45)
    return ops(old).where(observed,join(now+eta,incoming),old)

def nominal(now, plan, dz=0., lead=None):
    hit=plan[:,0:1]
    w=plan[:,1:2]
    period=(2*w/GRAVITY).clip(.30,.68)
    phase=(now+(LEAD if lead is None else lead)-hit-dz)/period
    # Keep following the last prediction through gaps in the camera stream.
    return phase-ops(phase).floor(phase),period

def observation(p,B,v,ref,rv,track,plan,now,previous,lead=None):
    # 12 camera, 15 proprioception, 3 timing and 6 previous actions.
    m=ops(p)
    zero=p[:,2:3]*0
    dest=join(track[:,6:8],zero+.02)
    rel=join(local(B,track[:,:3]-p)*4,local(B,track[:,3:6]-v)/3,
             local(B,dest-p)*8,track[:,8:9]*2,track[:,9:10]*5,track[:,10:11])
    rel=m.where(track[:,10:11]>.5,rel,rel*0)
    phase,period=nominal(now,plan,lead=lead)
    phi=phase*(2*np.pi)
    return join(rel,local(B,-p)*8,B[:,2,:],local(B,v)*4,
                local(B,ref-p)*20,local(B,rv)*4,m.sin(phi),m.cos(phi),period*2,previous)

def command(p,B,ref,track,plan,now,a,lead=None):
    """Action = delta speed (u,v,n), normal correction (u,v), time shift."""
    m=ops(p)
    ok=track[:,10:11]
    z=p[:,2:3]*0
    dest=track[:,6:8]
    speed=((dest-p[:,:2])*5).clip(-.12,.12)*ok
    normal=(-.35*dest-.16*track[:,3:5]).clip(-.06,.06)*ok
    # Project the horizontal feedforward onto the plane of the blade.
    tangent=local(B,join(speed,z))[:,:2]+.045*a[:,:2]
    n0=local(B,join(normal,z+1))
    n=world(B,join(n0[:,:2]+a[:,3:5]*.028,n0[:,2:3]))
    n=n/m.sqrt((n*n).sum(1)[:,None]+1e-10)
    # At the planned intercept, u_n=(desired outgoing speed-e*incoming)/(1+e).
    # e0 is a nominal setting, never read the randomized episode coefficient.
    phase,T=nominal(now+.008,plan,a[:,5:6]*.055,lead=lead)
    e0=NOMINAL_E
    speed0=((np.sqrt(2*GRAVITY*APEX)-e0*plan[:,1:2])/(1+e0)).clip(-.075,CAP)
    amp=m.minimum(speed0+GAIN*a[:,2:3],SLOPE*T)
    r=m.where(phase<.5,phase,phase-1)
    f=1-4*abs(r)
    g=r*(1-2*abs(r))
    vn=(amp*f+5*(amp*T*g-ref[:,2:3])).clip(-CAP,CAP)
    vector=world(B,join(tangent,vn))
    return join(vector,n[:,:2].clip(-.095,.095))
