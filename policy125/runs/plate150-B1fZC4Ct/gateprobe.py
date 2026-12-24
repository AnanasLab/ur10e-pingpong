from roll150 import *
from multiprocessing import Pool
def test(i):
    seed,a,b=i
    bias=np.array([0,0,a,0,0,b,0],np.float32)
    x,_,_,r=rollout((seed,[np.zeros((7,156),np.float32),bias],0.,94,False))
    return dict(seed=seed,a=a,b=b,z=r['heights'],active=len(x),eta=x[::6,8].round(2).tolist(),z_arm_mm=(x[::6,13]*50).round(1).tolist(),blocked=r['blocked'])
with Pool(10) as pool, open('gatescan.jsonl','w') as f:
 for row in pool.imap(test,[(seed,a,b) for seed in range(12000,12008) for a,b in [(0,0),(1.4,-1.7),(1.4,0),(1.4,1.7),(-1.4,0)]]):
    print(json.dumps(row),file=f,flush=True)
