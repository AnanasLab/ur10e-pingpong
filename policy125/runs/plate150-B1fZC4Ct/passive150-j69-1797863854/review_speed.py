from pathlib import Path
import numpy as np, json,io
from multiprocessing import Pool
d=Path('review1')
script=Path('roll150.py').read_text()
script=script.replace('X=[];A=[];', 'extras=[];X=[];').replace('X=[];R=[];', 'X=[];A=[];R=[];')
script=script.replace('                s=b.advance()', '''                v=b.ball.qvel[:3].copy()
                rad=b.ball.qpos[:3]-b.racket.qpos[:3]
                n=b.R[:,2]
                vr=b.racket.qvel[:3]+np.cross(b.R@b.racket.qvel[3:],rad)
                s=b.advance()''').replace('                        controlled+=1','''                        controlled+=1
                        vin=-(v@n);target=np.sqrt(9.81*np.expm1(.60*c['drag'])/c['drag'])
                        need=(target-b.last_e*vin)/(1+b.last_e)
                        extras.append([float(vr@n),float(need),float(vin),float(b.last_e),float(player.eta)])''').replace('row=dict(seed=seed','row=dict(details=extras,seed=seed')
exec(compile(script.split("if __name__")[0],"roll150.py","exec"))
with np.load(d/'last.npz') as z:params=[z[k] for k in z.files]
def trial(i):return rollout((i,params,0.,96,True))[-1]
with Pool(4) as pool, (d/'speed.jsonl').open('w') as f:
    for row in pool.imap(trial,range(90560,90600)):print(json.dumps(row,default=float),file=f,flush=True)
rows=list(map(json.loads,open(d/'speed.jsonl')))
for j in range(2):
 a=np.array([r['details'][j] for r in rows if len(r['details'])>j])
 print(j,len(a),np.percentile(a,[10,50,90],axis=0),int(sum(a[:,0]>=a[:,1])))
