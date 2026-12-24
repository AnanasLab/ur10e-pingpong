"""Evaluate alternate INITIAL weights only, using training mounts and disjoint seeds."""
import numpy as np,json
from multiprocessing import Pool
from roll150 import rollout
from train150 import metrics
import sys
with np.load('initial.npz') as z:w=dict(z)
def run(key):
    seed,a,b,c=key
    weights=dict(w)
    weights['5.weight']=w['5.weight'].copy()
    weights['5.bias']=w['5.bias'].copy()
    weights['5.weight'][3,146:148]=a,b
    weights['5.bias'][3]=c
    row=rollout((seed,weights,0.,365,False))[-1]
    return [row]
if __name__=='__main__':
    cases=json.loads(sys.argv[1])
    n=int(sys.argv[2])
    start=int(sys.argv[3])
    with Pool(9) as pool:
        for a,b,c in cases:
            batch=pool.map(run,[(k,a,b,c) for k in range(start,start+n)])
            summary=metrics(batch)
            print(a,b,c,*(round(summary[k],2) if summary[k] is not None else None for k in ('ret','ten_reached','ten_in_band','three_in_band','raw_hits','first_apex_cm','in_band_per_start','arm_blocked')),round(summary['load_rms'][0],2),flush=True)
