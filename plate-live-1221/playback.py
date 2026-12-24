import numpy as np,time
from real import solve
from plate import SHIFT
from pathlib import Path
from plate import Q,FACE,WIDTH,attach
from backends.stand.servo import register
from engine import rally
class Replay:
    shift=np.zeros(3)
    def __init__(self,d):self.rows=d
    def reset(self):
        self.i=0; self.epoch=time.monotonic()
    def read(self,t):
        while self.i<len(self.rows) and self.rows[self.i,0]<=t-self.epoch:
            p=self.rows[self.i];self.i+=1
            yield self.epoch+p[0],self.epoch+p[1:4]+[.070,.0673,.0805],p[4:].reshape(3,5)
def test(hw,path):
    d=np.load('logs/roll2.npz')
    hw.pos=register(.040)
    neutral=d['neutral']
    mount=attach(neutral,FACE,np.eye(3))
    neutral=solve(Q,mount)
    print('Replay',np.degrees(neutral))
    rally(hw.connect,hw.pos,Replay(d['packets']),neutral,mount,path)

