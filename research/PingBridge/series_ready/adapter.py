"""Policy to Sorbonne position stream. One bounded stroke, unchanged station limits."""
import time,json
from copy import copy
import numpy as np
from jog.motion import Planner,feedback
from sorbonne_control.control import DT,vector
from model import Q,D,Policy,blade

# One tolerance for the starting pose and the end of a return, in radians.
START_TOL = 0.002

def reference(c,cmd):
    _,R,J=blade(c.frames)
    v=J@c.v[:6]
    # Use the same paddle Jacobian and twist increments as the training servo.
    delta=np.clip(cmd[:3]-v[:3],[-.0068,-.0068,-.0384],[.0068,.0068,.0384])
    acc=np.clip(121*(-R[:2,1]-cmd[3:])[::-1]*[1,-1]-16*v[3:5],-1.8,1.8)
    twist=np.r_[v[:3]+delta,v[3:5]+DT*acc,0.]
    u=np.linalg.solve(J,twist)
    if not np.isfinite(u).all() or max(abs(u))>=5:raise ValueError('IK out of range')
    # Stay below the existing measured-joint and RTDE increment bounds.
    u/=max(1.,max(abs(u))/.14,np.linalg.norm(u)/.24)
    ticks=np.clip(np.ceil(max(abs(u))/(2*DT)),1,100)
    scale=ticks*DT*(1-(ticks-1)*DT/max(max(abs(u)),1e-12))
    return np.r_[c.x[:6]+u*scale,c.x[6]]

class Bridge(Planner):
    def __init__(self):
        super().__init__()
        self.policy=Policy()
        self.cmd=None
        self.calls=0
    def reset(self,x):
        if np.max(abs(x[:6]-Q))>START_TOL:raise ValueError('Expected indexed paddle pose')
        super().reset(x)
        self.policy.reset()
        self.cmd=None
        self.calls=0
        self.origin=x.copy()
    def drive(self,x,dq,packet,*,deadline=None,publish=None):
        c=self.controller
        if max(abs(x[:6]-self.origin[:6]))>.075 or max(abs(x[:6]-c.x[:6]))>.030:
            raise RuntimeError('Stroke envelope or tracking error')
        reason=c.braking_path(x,vector(np.r_[dq,0.]))
        if reason:raise RuntimeError('Measured stopping path: '+str(reason))
        if packet=='brake':
            self.cmd=None
        elif packet is not False:
            ts,track=packet
            if self.calls and (ts<=self.last or ts-self.last>.045):
                raise RuntimeError('Observation gap')
            self.cmd=self.policy.evaluate(x,dq,c,ts,track)
            self.calls+=1
            self.last=ts
        proposal=copy(c)
        if self.cmd is not None:
            proposal.step(reference(c,self.cmd),deadline=deadline)
        else:
            proposal.brake()
        if proposal.why and proposal.why!='cancel':raise RuntimeError('Planner: '+str(proposal.why))
        goal=self._checked_goal(x,proposal)
        if abs(proposal.x[6]-self.origin[6])>1e-10 or max(abs(goal-self.origin[:6]))>.075:
            raise RuntimeError('Stroke boundary')
        if deadline is not None and time.monotonic()>=deadline:
            raise TimeoutError('Policy deadline')
        if publish is not None and not publish(goal,deadline=deadline):
            raise TimeoutError('RTDE deadline')
        c.commit(proposal.v,proposal.why)
        return goal

class Replay:
    """Saved detections, never saved joint commands. RTDE sets the timebase."""
    def __init__(self,index):
        self.seq=json.loads((D/'trials.json').read_text())[index-1]
        self.i=0
        if not self.seq:raise ValueError('Empty observation recording')

    @property
    def complete(self):
        return self.i==len(self.seq)

    def __call__(self,r,elapsed):
        ts=elapsed-.25
        if ts<0:return False
        if ts>self.seq[-1]['t']+.016 or ts>.5:return None
        packet=False
        while self.i<len(self.seq) and self.seq[self.i]['t']<=ts:
            s=self.seq[self.i]
            packet=(s['t'],s['track'])
            self.i+=1
        return packet
