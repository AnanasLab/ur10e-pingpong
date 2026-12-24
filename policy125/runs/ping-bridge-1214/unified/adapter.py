"""Policy to Sorbonne position stream. Policy and paddle commands are independent of the source of observations."""
import time,json
from copy import copy
import numpy as np
from jog.motion import Planner,feedback
from sorbonne_control.control import DT,vector,ACC
from model import Q,D,Policy,blade

# One tolerance for the starting pose and the end of a return, in radians.
START_TOL = 0.002

def reference(c,cmd,joint_scale=1.):
    _,R,J=blade(c.frames)
    v=J@c.v[:6]
    # Use the same paddle Jacobian and twist increments as the training servo.
    delta=np.clip(cmd[:3]-v[:3],[-.0068,-.0068,-.0384],[.0068,.0068,.0384])
    acc=np.clip(121*(-R[:2,1]-cmd[3:])[::-1]*[1,-1]-16*v[3:5],-1.8,1.8)
    twist=np.r_[v[:3]+delta,v[3:5]+DT*acc,0.]
    u=np.linalg.solve(J,twist)
    if not np.isfinite(u).all() or max(abs(u))>=5:raise ValueError('IK out of range')
    # Stay below the existing measured-joint and RTDE increment bounds.
    u/=max(1.,max(abs(u))/(.14*joint_scale),np.linalg.norm(u)/(.24*joint_scale))
    ticks=np.clip(np.ceil(max(abs(u))/(2*DT)),1,100)
    scale=ticks*DT*(1-(ticks-1)*DT/max(max(abs(u)),1e-12))
    return np.r_[c.x[:6]+u*scale,c.x[6]]

class Paddle(Planner):
    """One control tick. cmd = [vx, vy, vz, tilt_x, tilt_y], None requests braking."""
    profile = 80

    def reset(self, x):
        super().reset(x)
        self.origin = x.copy()

    def send(self, x, dq, cmd, *, deadline=None, publish=None):
        c=self.controller
        if max(abs(x[:6]-self.origin[:6]))>.075 or max(abs(x[:6]-c.x[:6]))>.030:
            raise RuntimeError('Stroke envelope or tracking error')
        reason=c.braking_path(x,vector(np.r_[dq,0.]))
        if reason:raise RuntimeError('Measured stopping path: '+str(reason))
        proposal=copy(c)
        if cmd is not None and self.profile == 90:
            target = reference(c, cmd, joint_scale=1.3)
            # The existing shared controller reads ACC from its module. This
            # single-threaded process scopes the setting to the stroke step.
            saved = ACC[:6].copy()
            try:
                ACC[:6] = 6.
                proposal.step(target, deadline=deadline)
            finally:
                ACC[:6] = saved
        elif cmd is not None:
            proposal.step(reference(c,cmd),deadline=deadline)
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


class Bridge(Paddle):
    """A new observation updates the command. Servo ticks reuse it between observations."""
    def __init__(self, *, calibrated=False, profile=80):
        if profile not in (80, 90):
            raise ValueError("Unknown paddle profile")
        super().__init__()
        self.profile = profile
        if profile == 90:
            self.g.tcp_limit = .090
        self.policy = Policy(calibrated=calibrated)
        self.calls = 0
        self.cmd = None

    def reset(self, x):
        if np.max(abs(x[:6] - Q)) > START_TOL:
            raise ValueError('Expected indexed paddle pose')
        super().reset(x)
        self.policy.reset()
        self.cmd = None
        self.calls = 0

    def drive(self, x, dq, packet, *, deadline=None, publish=None):
        if packet == 'brake':
            self.cmd = None
        elif packet is not False:
            ts, track = packet
            if self.calls and (ts <= self.last or ts - self.last > .045):
                raise RuntimeError('Observation gap')
            self.cmd = self.policy.evaluate(x, dq, self.controller, ts, track)
            self.last = ts
            self.calls += 1
        return self.send(x, dq, self.cmd, deadline=deadline, publish=publish)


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
