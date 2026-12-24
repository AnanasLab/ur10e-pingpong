"""Compare requested and physical J4 maxima up to the first active contact on common starts."""
from pathlib import Path
import numpy as np, json
from multiprocessing import Pool
import roll150 as r
import winter150 as w
from holdout import floor
w.field=floor
old=dict(np.load("before.npz"))
new=dict(np.load("paired.npz"))
old["cross"]=np.zeros_like(new["cross"])
models={"before":old,"paired":new}
class Measured(Exception): pass
advance=r.Bench.advance
goal=r.Player.goal
def step(self):
    out=advance(self)
    if active and neutral is not None:
        actual.append(abs(self.q[3]-neutral))
        if len(self.impacts)>=2:
            raise Measured
    return out
def capture(self,raw):
    global active,neutral
    neutral=self.q0[3]
    active=True
    v=goal(self,raw)
    requested.append(abs(v[3]-neutral))
    return v
r.Bench.advance=step
r.Player.goal=capture
def test(job):
    global actual,requested,active,neutral
    active=False;actual=[];requested=[];neutral=None
    tag,s=job
    try:r.rollout((s,models[tag],0.,365,True))
    except Measured:
        return dict(tag=tag,seed=s,req=float(np.rad2deg(max(requested))),actual=float(np.rad2deg(max(actual))))
    return dict(tag=tag,seed=s,req=None,actual=None)
if __name__=="__main__":
    with Pool(8) as p:
        rows=p.map(test,[(k,s) for s in range(944000,944100) for k in models])
    with open('j4_first.jsonl','w') as f:
        for x in rows:print(json.dumps(x),file=f)
    shared={x['seed'] for x in rows}-{x['seed'] for x in rows if x['req'] is None}
    for k in models:
        print(k,len(shared),'median requested and actual [deg]',np.median([[x['req'],x['actual']] for x in rows if x['tag']==k and x['seed'] in shared],axis=0))
