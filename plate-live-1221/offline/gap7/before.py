from plate_ballistic import Ballistic as Base, arrays, fit
import numpy as np
class ShearCorrected(Base):
    def push(self,rays,hit):
        # Linear camera bias per metre above the neutral contact plane.
        if hit is not None:
            self.xy=hit[1][:2]-self.origin[:2]
        x,y=getattr(self,'xy',(0.,0.))
        shear=np.array([.032*np.clip(1+x/.13,0,1),.008,0.])
        z0=self.origin[2]+.020
        adjusted=[(t,j,o-shear*(o[2]-z0),u-shear*u[2]) for t,j,o,u in rays]
        return super().push([(t,j,o,u/np.linalg.norm(u)) for t,j,o,u in adjusted],hit)

from collections import deque

class Ballistic(ShearCorrected):
    """Separate consecutive arcs across a stereo dropout near the plate."""
    def __init__(self,*args):
        super().__init__(*args)
        self.elev={1:deque(maxlen=5),2:deque(maxlen=5)}
        self.turn=None
        self.recovered=[]

    def push(self,rays,hit):
        old=self.plan
        flight=self.flight
        # A fixed camera can time the reversal even when depth is unavailable.
        for t,j,o,u in rays:
            if j==0:continue
            ts=t+self.delta[j]
            q=self.elev[j]
            if q and ts<=q[-1][0]:continue
            q.append((ts,u[2]))
            if len(q)<5 or old is None or self.start is None:continue
            a,b,c,d,e=q
            if not (.04<e[0]-a[0]<.10 and c[0]-self.start>.2):continue
            if abs(c[0]-old[3])>.05:continue
            if not (a[1]>b[1]>c[1]<d[1]<e[1]):continue
            if min(a[1]-c[1],e[1]-c[1])<.025:continue
            self.turn=(flight,c[0],j)
        # Keep the original stereo path whenever it identified the bounce.
        super().push(rays,hit)
        if old is None or flight!=self.flight:return self.plan
        if hit is not None and self.turn is not None and self.turn[0]==flight:
            _,at,j=self.turn
            t,p,_=hit
            h=t-at
            z=p[2]-self.origin[2]-.020
            # Require reacquired 3D above the face, consistent with upward flight.
            if .055<h<.18 and .55*h<z<4*h and abs(p[:2]-self.origin[:2]-old[4]).max()<.04+1.5*h:
                self.start=at
                self.flight+=1
                self.low=self.plan=self.turn=None
                self.recovered.append((self.flight,at,j))
                # Rays already in the buffer. Refit only the outgoing arc.
                if rays:
                    for _ in rays:self.buf.pop()
                    return super().push(rays,None)
                return None
        # A missed reversal must not slide the previous contact deadline
        # forward. Continue collecting rays while waiting for confirmation.
        if self.plan is not None and self.plan[2]>old[3]+.025:
            self.plan=old
        return self.plan
