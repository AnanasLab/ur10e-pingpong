import cached,search_roll, numpy as np
from multiprocessing import Pool
def check(seed):
    for j in ('search1','parent'):
        with np.load(j+'.npz') as z:p=dict(z)
        a=search_roll.rollout((seed,p,0.,365,False))
        x=cached.rollout((seed,p,0.,365,False))
        print(seed,j,a[-1]['heights'],x[-1]['heights'],flush=True)
        for l,r in zip(a[:3],x[:3]):np.testing.assert_array_equal(l,r)
with Pool(6) as pool:pool.map(check,range(550310,550316))

