from forecast49 import Ballistic as Original
from collections import deque
class Ballistic(Original):
    """Recover an occluded bounce from the elevation minimum of one fixed camera."""
    def __init__(self,*args):
        super().__init__(*args)
        self.elev={1:deque(maxlen=6),2:deque(maxlen=6)}
        self.recovered=[]
    def push(self,rays,hit):
        for t,j,o,u in rays:
            if j==0:continue
            ts=t+self.delta[j]
            q=self.elev[j]
            if q and ts<=q[-1][0]:continue
            q.append((ts,u[2]))
            if len(q)<5 or self.plan is None or self.start is None:continue
            a,b,c,d,e=list(q)[-5:]
            if not (.04<e[0]-a[0]<.10 and c[0]-self.start>.2):continue
            if abs(c[0]-self.plan[3])>.05:continue
            if not (a[1]>b[1]>c[1]<d[1]<e[1]):continue
            if min(a[1]-c[1],e[1]-c[1])<.025:continue
            self.start=c[0]
            self.flight+=1
            self.low=self.plan=None
            self.recovered.append((self.flight,c[0],j))
        return super().push(rays,hit)
