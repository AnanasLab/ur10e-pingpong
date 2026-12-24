from pathlib import Path
import sys,os, numpy as np, json
from multiprocessing import Pool
sys.path.insert(0,os.getcwd())
import holdout as h
def test(seed):
    _,a,_,r=h.rollout((seed,z,0.,365,True))
    r['maxgoal']=np.abs(a).max(0).tolist() if len(a) else []
    return r
if __name__=='__main__':
    name=sys.argv[1]
    seed,n=map(int,sys.argv[2:4])
    z=dict(np.load(name+'.npz'))
    prefix=name+'.full'+str(seed)
    with Pool(6) as pool,open(prefix+'.jsonl','w') as f:
        rows=[]
        for r in pool.imap(test,range(seed,seed+n)):
            rows.append(r);print(json.dumps(r),file=f,flush=True)
    s=h.describe(rows)
    print(json.dumps(s))
    Path(prefix+'.json').write_text(json.dumps(s,indent=2))

