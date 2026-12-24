from pathlib import Path
import numpy as np,json,sys
from multiprocessing import Pool
from player150 import Player
raw=Path('original_roll.py').read_text().split("if __name__")[0]
before="""                ang=b.v.copy()
                v=b.ball.qvel[:3].copy()
                rad=b.ball.qpos[:3]-b.racket.qpos[:3]
                n=b.R[:,2]
                vr=b.racket.qvel[:3]+np.cross(b.R@b.racket.qvel[3:],rad)
                at=b.d.time-b.base
                s=b.advance()"""
after="""                if rise is not None:
                    tau=b.d.ctrl[:6]-b.d.qfrc_bias[:6]-b.J[2,:6]*b.weight[2]
                    diag.append(np.r_[at,vr@n, load, tau, b.q-neutral, b.v, (b.v-ang)/.008, b.control.x[:6]-neutral, acc,jerk, player.J[2]*ang, s['R'][0,2],s['R'][1,2], player.eta])
                if len(b.impacts)>hitno:"""
hit="""                        controlled+=1
                        vin=-(v@n);target=np.sqrt(9.81*np.expm1(.60*c['drag'])/c['drag'])
                        need=(target-b.last_e*vin)/(1+b.last_e)
                        extras.append([float(vr@n),float(need),float(vin),float(b.last_e),float(player.eta),at,float(b.impacts[-1]-b.base)])"""
script=raw.replace('X=[];A=[];', 'extras=[];diag=[];X=[];A=[];').replace('                s=b.advance()',before).replace('                if len(b.impacts)>hitno:',after).replace('                        controlled+=1',hit).replace('row=dict(seed=seed','row=dict(details=extras,trace=diag,seed=seed')
exec(compile(script,'roll150_measured','exec'))
prefix,weight,n,seed,horizon,workers,*modes=sys.argv[1:]
folder=Path(prefix)
folder.mkdir(exist_ok=True)
with np.load(weight) as z:params=[z[k] for k in z.files]
def trial(item):
    i,name=item
    Player.mode,lead,gain,follow=name.split(':')
    Player.lead=float(lead)
    Player.gain=float(gain)
    Player.follow=float(follow)
    r=rollout((i,params,0.,int(horizon),True))[-1]
    r['mode']=name
    m=np.array(r.pop('trace'))
    np.savez_compressed(folder/f'{i}-{name}.npz',trace=m)
    return r
with Pool(int(workers)) as pool, (folder/'runs.jsonl').open('w') as f:
    for row in pool.imap(trial,[(k,m) for k in range(int(seed),int(seed)+int(n)) for m in modes]):
        print(json.dumps(row,default=float),file=f,flush=True)

