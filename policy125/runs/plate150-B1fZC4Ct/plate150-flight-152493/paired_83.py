"""Extra paired holdout, vary the minimum local restitution only."""
import holdout as h
import numpy as np, json
from pathlib import Path
from multiprocessing import Pool
def test(job):
    key,lo,seed=job
    h.w.field=lambda c,x,y:max(lo,h.original(c,x,y))
    _,a,_,r=h.rollout((seed,models[key],0.,365,True))
    r['maxgoal']=np.abs(a).max(0).tolist() if len(a) else []
    return r
if __name__=='__main__':
    models={'paired':dict(np.load('paired.npz'))}
    with Pool(10) as pool:
        for key,lo in [('paired',.83)]:
            name=key+'_'+str(round(lo*100))+'-944000'
            rows=[]
            with open(name+'.jsonl','w') as f:
                for r in pool.imap(test,[(key,lo,seed) for seed in range(944000,944100)]):
                    rows.append(r);print(json.dumps(r),file=f)
            s=h.describe(rows)
            print(name,s,flush=True)
            Path(name+'.summary').write_text(json.dumps(s,indent=2))

