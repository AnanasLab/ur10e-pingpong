from pathlib import Path
import sys,os, numpy as np, json
from multiprocessing import Pool
sys.path.insert(0,os.getcwd())
import holdout as h
from roll_streak import rollout
def test(seed):
    _,a,_,r=rollout((seed,z,0.,600,True))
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
    s['old_band']=s.pop('band')
    s['old_three_band']=s.pop('three_band')
    s['old_good']=s.pop('good')
    heights=[r['heights'] for r in rows]
    samples=np.array([v for hts in heights for v in hts])
    s.update(ten_ge25=sum(len(x)>=10 and min(x[:10])>=.25 for x in heights),
             good=sum(v>=.25 for x in heights for v in x)/n,
             median_cm=float(np.median(samples)*100),p95_cm=float(np.percentile(samples,95)*100),
             max_cm=float(samples.max()*100),horizon_count=sum(x['end']=='horizon' for x in rows))
    print(json.dumps(s))
    Path(prefix+'.json').write_text(json.dumps(s,indent=2))

