"""Evaluate the trained policy in Winter with the three full RGB camera streams and YOLO."""
from impact150 import touching
from env150 import WinterPlate,Detector,Sight
from player150 import Player,forward
import json,time,sys,hashlib
import numpy as np
from pathlib import Path
from io import BytesIO
def test(seed,weights,sight,detector):
    env=WinterPlate(seed,sight,detector,contact_hz=24000)
    try:
        obs=env.reset()
        policy=Player(obs['neutral'])
        counts=0;z=None;apex=[];first=None;steps=0;blocked=0
        b=env.b
        while obs['t']<19. and steps<365:
            obs.update(ref=b.control.x[:6],dref=b.control.v[:6])
            x=policy.update(obs)
            goal=None
            if x is not None:
                if first is None:first=obs['t']
                steps+=1
                goal=policy.goal(forward(x,weights)[:6])
            obs=env.step(goal)
            blocked+=int(b.control.blocked)
            if len(b.impacts)>counts:
                counts=len(b.impacts)
                if counts>1 and first is not None and b.impacts[-1]-b.impacts[-2]>.17:
                    launch=b.racket.qpos[2]+.020;z=0.
            if z is not None and not touching(b):
                z=max(z,b.ball.qpos[2]-launch)
                if b.ball.qvel[2]<=0:
                    apex.append(round(100*z,2));z=None
                    if len(apex)>=10:break
            if b.ball.qpos[2]<b.racket.qpos[2]-.078:break
        return dict(seed=seed,contact=b.impacts[0]-b.base if counts else None,first_command=first,steps=steps,images=3*env.batches,blocked=blocked,held=b.supported(),heights_cm=apex)
    finally:env.close()
if __name__=='__main__':
    root=Path(sys.argv[1])
    raw=(root/(sys.argv[2]+'.npz')).read_bytes()
    with np.load(BytesIO(raw)) as z:weights=dict(z)
    h=hashlib.sha256(raw).hexdigest()[:16]
    (root/('rgb-'+h+'.npz')).write_bytes(raw)
    s=Sight();r=Detector()
    try:
        for i in map(int,sys.argv[3:]):
            row=test(i,weights,s,r)
            line=json.dumps(dict(weights=h,**row),default=float)
            with (root/'rgb.jsonl').open('a') as f:print(line,file=f)
            print(line,flush=True)
    finally:r.close();s.close()

