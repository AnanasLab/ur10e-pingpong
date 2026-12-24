"""Log only. Use cross.py unchanged and add telemetry around each step in both arms."""
import cross, json
from pathlib import Path
import numpy as np
orig=cross.Player.update
current=None
def update(self,obs):
    x=orig(self,obs)
    global current
    current=self
    return x
cross.Player.update=update
advance=cross.WinterPlate.reset
def reset(self):
    o=advance(self)
    b=self.b
    fn=b.advance
    def track():
        last=len(b.impacts)
        res=fn()
        if len(b.impacts)>last:
            plan=current.plan if current else None
            row=dict(arm=arm,n=len(b.impacts)-1,time=b.impacts[-1]-b.base,forecast=plan[3] if plan else None,stamp=plan[2] if plan else None,flight=current.flight if current else None,velocity=b.racket.qvel[:3].tolist(),ball=b.ball.qvel[:3].tolist(),q4=b.q[3],dq4=b.v[3],goal=b.goal[3],contact=bool(cross.touching(b)))
            print('TRACE',json.dumps(row),flush=True)
        return res
    b.advance=track
    return o
cross.WinterPlate.reset=reset
root=Path(__file__).parent
weights=dict(np.load(root/'chosen44.npz'))
s=cross.Sight();r=cross.Detector()
try:
    for arm in ['sensor','rgb']:
        current=None
        row=cross.compare(2,weights,s,r,arm)
        print(arm,row['heights_cm'])
finally:r.close();s.close()
