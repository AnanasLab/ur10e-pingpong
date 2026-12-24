"""Paired holdout report with one static, one i.i.d. PPO and one current actor."""
import sys,json,time,os
from pathlib import Path
import numpy as np
from multiprocessing import Pool
import winter150 as w
from roll150 import rollout
from train150 import metrics
from collections import Counter
original=w.field
def floor(c,x,y):
    return max(.85,original(c,x,y))
def test(job):
    key,seed=job
    w.field=floor if key.endswith('_85') else original
    _,a,_,r=rollout((seed,models[key],0.,365,True))
    r['maxgoal']=np.abs(a).max(0).tolist() if len(a) else []
    return r
def describe(rows):
    a=metrics([[r] for r in rows])
    z=[r['heights'] for r in rows]
    outs=np.array([r['outgoing'][0] for r in rows if r['outgoing']])
    return dict(n=len(z),hits=a['raw_hits'],apex_mean=np.mean(list(map(len,z))),median=np.median(list(map(len,z))),ten=a['ten_reached'],band=a['ten_in_band'],three_band=a['three_in_band'],good=a['in_band_per_start'],r=a['ret'],load=a['load_rms'][0],v=np.median(outs[:,3]) if len(outs) else 0.,horizontal=np.median(np.linalg.norm(outs[:,1:3],axis=1)) if len(outs) else 0.,first=a['first_apex_cm'],maxgoal=np.round(np.degrees(np.median([r['maxgoal'] for r in rows if r['maxgoal']],0)),3).tolist(),hold=a['held'],blocked=a['arm_blocked'],hist=Counter(map(len,z)))
if __name__=='__main__':
    initial=dict(np.load('chosen44.npz'))
    old=dict(np.load('before.npz'))
    old['cross']=np.zeros_like(initial['cross'])
    still=dict(initial)
    for k in ['cross','5.actor.weight','5.actor.bias']:still[k]=np.zeros_like(initial[k])
    models={'before':old,'still':still,'selected':initial,'selected_85':initial}
    n=int(sys.argv[2]);seed=int(sys.argv[1])
    keys=sys.argv[3:]
    for key in keys:
        if key not in models:models[key]=dict(np.load(key.removesuffix('_85')+'.npz'))
    with Pool(int(os.environ.get('CPUS',8))) as pool:
        for key in keys:
            name=key+'-'+str(seed)
            with open(name+'.jsonl','w') as f:
                rows=[]
                for x in pool.imap(test,[(key,s) for s in range(seed,seed+n)]):
                    rows.append(x);print(json.dumps(x),file=f,flush=True)
            out=describe(rows)
            print(name,json.dumps(out),flush=True)
            Path(name+'.summary').write_text(json.dumps(out,indent=2))

