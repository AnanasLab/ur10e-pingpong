"""Compare profiles without touching the ongoing PPO run. Same sensor streams and seeds."""
from pathlib import Path
import numpy as np,json,sys
from multiprocessing import Pool
import roll150
from profile150 import ctrl,stock
from winter150 import Bench,episode,WIDTH,FACE,Q
from player150 import Player,forward
from fusion import DELAY
from roll150 import Sensor,mounts
D=Path(sys.argv[1])
modes=sys.argv[2:]
with np.load(D/'last.npz') as z:params=[z[k] for k in z.files]
# Mirror the original 8 ms sampling; the extra diagnostics do not enter the policy.
script=Path('roll150.py').read_text().split('def rollout(job):')[1].split("if __name__")[0]
before="""                v=b.ball.qvel[:3].copy()
                rad=b.ball.qpos[:3]-b.racket.qpos[:3]
                n=b.R[:,2]
                vr=b.racket.qvel[:3]+np.cross(b.R@b.racket.qvel[3:],rad)
                x0=b.control.x[:6].copy();v0=b.control.v[:6].copy()
                at=b.d.time-b.base
                s=b.advance()
                if rise is not None:
                    req=ctrl.arm_approach(b.goal-x0)
                    ratio=np.abs(req-v0)/(.008*ctrl.ACC[:6])
                    J=player.J[2]
                    diag.append([at,vr@n,J@req,J@b.control.v[:6],J@(b.goal-neutral),J@(x0-neutral),J@(b.q-neutral),float(ratio.max()),int(ratio.argmax())+1,*((b.control.v[:6]-v0)/.008),b.racket.qvel[2]])
"""
hit="""                        controlled+=1
                        vin=-(v@n);target=np.sqrt(9.81*np.expm1(.60*c['drag'])/c['drag'])
                        need=(target-b.last_e*vin)/(1+b.last_e)
                        extras.append([float(vr@n),float(need),float(vin),float(b.last_e),float(player.eta),at,float(b.impacts[-1]-b.base)])"""
script=script.replace('X=[];A=[];', 'extras=[];diag=[];X=[];A=[];').replace('                s=b.advance()',before).replace('                        controlled+=1',hit).replace('row=dict(seed=seed','row=dict(details=extras,trace=diag,seed=seed')
exec(compile('def measured(job):'+script,'roll150_measured','exec'))
def trial(item):
    i,name=item
    limits={'stock':[2]*6,'wrist':[2,2,2,9,9,2],'six':[6]*6,'j69':[6,6,6,9,9,6]}
    ctrl.ACC=np.r_[limits[name],stock.ACC[6]]
    ctrl.ACC.setflags(write=False)
    r=measured((i,params,0.,96,True))[-1]
    r['profile']=name
    return r
with Pool(7) as pool, (D/('test-'+'-'.join(modes)+'.jsonl')).open('w') as f:
    for row in pool.imap(trial,[(k,m) for k in range(90560,90600) for m in modes]):
        print(json.dumps(row,default=float),file=f,flush=True)

