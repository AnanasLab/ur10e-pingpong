"""One-way transport simulation. All internal times are milliseconds, on a shared clock."""
from heapq import heappop, heappush
import numpy as np

def jitter(center, halfwidth, seed, quantum=None):
    """Make an independent latency function. May be replaced by e.g. a recorded trace."""
    if center < halfwidth or halfwidth < 0:
        raise ValueError('Delays must be non-negative.')
    if halfwidth == 0:
        return lambda index, timestamp: center
    gen=np.random.default_rng(seed)
    if quantum is not None:
        n=int(halfwidth/quantum)
        return lambda index, timestamp: center+quantum*int(gen.integers(-n,n+1))
    return lambda index, timestamp: float(gen.uniform(center-halfwidth,center+halfwidth))

class Channel:
    """Hold latest packet. Never roll back the estimate when an older packet arrives late."""
    def __init__(self,latency):
        self.latency=latency
        self.queue=[]
        self.latest=None
        self.history=[]
    def put(self,stamp,value):
        delay=float(self.latency(len(self.history),stamp))
        if not np.isfinite(delay) or delay<0:
            raise ValueError('Invalid transport delay')
        if self.history and stamp<=self.history[-1][0]:
            raise ValueError('Source clock must increase')
        heappush(self.queue,(stamp+delay,stamp,value))
        self.history.append([stamp,stamp+delay])
    def drain(self,now):
        batch=[]
        while self.queue and self.queue[0][0]<=now:
            _,stamp,x=heappop(self.queue)
            batch.append((stamp,x))
        return batch
    def sample(self,now):
        for stamp,x in self.drain(now):
            if self.latest is None or stamp>self.latest[0]:
                self.latest=(stamp,x)
        return self.latest
