"""Paired parameter-space exploration on training starts. The deployed actor is unchanged."""
import numpy as np, json, time, sys
from multiprocessing import Pool
from pathlib import Path
from search_roll import rollout
with np.load('parent.npz') as z:base=dict(z)
key='5.actor.weight'
def perturb(axis,theta,amp):
    p=dict(base)
    p[key]=base[key].copy()
    p[key][axis,146:148]+=amp*np.array([np.sin(theta),np.cos(theta)])
    return p
def run(job):
    idx,axis,theta,amp,seed=job
    w=perturb(axis,theta,amp)
    row=rollout((seed,w,0.,365,False))[-1]
    return dict(idx=idx,axis=axis,theta=theta,amp=amp,**row)
def score(r):
    # Existing task and load reward plus explicit priority for subsequent returns.
    return r['ret']+len(r['heights'])+sum(.25<=h<=.35 for h in r['heights'])
if __name__=='__main__':
    rng=np.random.default_rng(5914)
    phases=(np.arange(12)+rng.random())*np.pi/6
    candidates=[(0,0.,0.)]+[(axis,theta,amp) for theta in phases for amp in [.075,.19] for axis in rng.permutation(6).tolist()]
    with Pool(11) as pool,open('phase_search.jsonl','w') as f:
        def evaluate(ids,start,n):
            jobs=[(i,*candidates[i],seed) for i in ids for seed in range(start,start+n)]
            values={i:[] for i in ids}
            for r in pool.imap(run,jobs):
                print(json.dumps(r),file=f,flush=True)
                values[r['idx']].append(r)
            rank=sorted(ids,key=lambda i:np.mean([score(r) for r in values[i]]),reverse=True)
            print('top',[(i,tuple(np.round(candidates[i],4).tolist()),round(np.mean([score(r) for r in values[i]]),2),round(np.mean([len(r['heights']) for r in values[i]]),2)) for i in rank[:8]],flush=True)
            return rank
        ids=evaluate(range(len(candidates)),530300,3)
        ids=evaluate(list(dict.fromkeys([0]+ids[:12])),530400,10)
        np.savez('search1.npz',**perturb(*candidates[ids[0]]))

