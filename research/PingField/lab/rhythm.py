"""Timing ablations. Positive paddle velocity near contact, same servo below."""
import numpy as np
from model import Policy, blade
class Rhythm(Policy):
    def __init__(self, mode):
        super().__init__(calibrated=True)
        self.mode=mode
        self.incoming=None
    def evaluate(self,x,dq,c,ts,track):
        cmd=super().evaluate(x,dq,c,ts,track)
        if not self.mode:return cmd
        if track[10]:
            self.incoming=9.81*(track[8]-.07)-track[5]
        if self.incoming is None:return cmd
        w=max(.4,self.incoming)
        eta=self.plan[0,0]-ts
        # Next period is shorter when the ball loses energy on the rubber.
        e=np.clip(.97-.13*w,.71,.89)
        period=np.clip(2*(e*w+.065)/9.81,.14,.65)
        lead,shift,rate,*extra=self.mode
        if extra:
            gain,xy=extra
            ref=blade(c.frames)[0]
            dest=np.clip(track[6:8],-.045,.045) if track[10] else ref[:2]
            cmd[:2]=np.clip(xy*(dest-ref[:2])-gain*ref[:2],-.05,.05)
            if not lead:return cmd
        phase=((lead-eta-shift*self.prev[0,5]*.055)/period+.5)%1.-.5
        z=blade(c.frames)[0][2]
        cmd[2]=np.clip(.33*(1-4*abs(phase))-rate*z,-.45,.45)
        return cmd
