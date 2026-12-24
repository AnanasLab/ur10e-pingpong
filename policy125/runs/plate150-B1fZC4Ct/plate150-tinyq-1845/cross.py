"""Evaluate YOLO and projected boxes on identical grips, initial conditions, controller and action delay draws."""
from env150 import WinterPlate,Detector,Sight
from player150 import Player,forward
from roll150 import Sensor,DELAY,FACE
from impact150 import touching
import numpy as np,json,sys
from pathlib import Path
from io import BytesIO
from hashlib import sha256
def compare(seed,weights,sight,detector,arm):
    env=WinterPlate(seed,sight,detector,contact_hz=24000)
    try:
        obs=env.reset()
        b=env.b
        policy=Player(obs['neutral'])
        sensor=Sensor(b.cfg,np.random.default_rng(seed+9057))
        steps=0;blocked=0;first=None;shots=[];peak=None;start=None;previous=None;apex=[]
        n=0
        while obs['t']<19. and steps<365:
            obs.update(ref=b.control.x[:6],dref=b.control.v[:6])
            x=policy.update(obs)
            goal=None
            if x is not None:
                if first is None:first=obs['t']
                steps+=1
                goal=policy.goal(forward(x,weights)[:6])
            t=obs['t'];old=b.ball.qpos[:3].copy()
            if arm=='rgb':
                obs=env.step(goal)
            else:
                if goal is not None:b.queued.append((t+env.rng.choice(DELAY),goal.copy()))
                env.tick+=1
                while b.d.time-b.base+1e-8<env.tick/60:s=b.advance()
                now=b.d.time-b.base
                sensor.add((t,now),old,s['ball'][:3],s['q'],b.ball.qvel[:3])
                obs=dict(t=now,q=b.q.copy(),dq=b.v.copy(),updates=sensor.read(now))
            blocked+=int(b.control.blocked)
            uvw=b.R.T@(b.ball.qpos[:3]-b.racket.qpos[:3])
            if len(b.impacts)>n:
                n=len(b.impacts)
                previous=b.impacts[-1]-b.base
                shots.append(dict(t=previous,xy_mm=uvw[:2]*1000,tilt=np.rad2deg(np.arccos(b.R[2,2])),e=b.last_e))
                if n>1 and first is not None and b.impacts[-1]-b.impacts[-2]>.17:
                    start=b.racket.qpos[2]+.020;peak=0.
            if peak is not None and not touching(b):
                peak=max(peak,b.ball.qpos[2]-start)
                if b.ball.qvel[2]<=0:
                    apex.append(round(100*peak,2));peak=None
                    if len(apex)>=10:break
            if b.ball.qpos[2]<b.racket.qpos[2]-.078:break
        return dict(seed=seed,arm=arm,first=first,steps=steps,images=3*env.batches,blocked=blocked,held=b.supported(),heights_cm=apex,impacts=shots,final_uv_mm=uvw[:2]*1000,neutral=env.neutral)
    finally:env.close()
if __name__=='__main__':
    root=Path(sys.argv[1])
    raw=(root/(sys.argv[2]+'.npz')).read_bytes()
    with np.load(BytesIO(raw)) as z:weights=dict(z)
    h=sha256(raw).hexdigest()[:16]
    (root/('rgb-'+h+'.npz')).write_bytes(raw)
    s=Sight();r=Detector()
    try:
        for i in map(int,sys.argv[3:]):
            for arm in ['sensor','rgb']:
                row=compare(i,weights,s,r,arm)
                line=json.dumps(dict(weights=h,**row),default=lambda v:np.asarray(v).tolist())
                with (root/'cross_checked.jsonl').open('a') as f:print(line,file=f)
                print(line,flush=True)
    finally:r.close();s.close()

