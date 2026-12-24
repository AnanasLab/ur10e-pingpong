import torch as t
import numpy as np
import fast,warm,stroke
from pathlib import Path
t.set_num_threads(2)
Path('pilot').mkdir(exist_ok=True)
u=t.linspace(0,1,100001)
e=fast.central(u)
assert abs(e[::5000]-e[::5000].sort()[0]).max()<1e-6
print(e[[0,10000,25000,50000,75000,90000,-1]])
assert (e*(1-fast.edge_loss(e,t.ones_like(e)))).min()>.57999
g=np.random.default_rng(44095)
ec=fast.central(t.tensor(g.random(400))).numpy()
for nominal in [.90,.73,.76,.80]:
    stroke.configure(6,True,e=nominal)
    warm.trial(z=.46,seed=329,log='pilot/e'+str(int(100*nominal)),coeff=ec)
