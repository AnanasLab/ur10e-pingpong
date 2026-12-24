"""Constant stroke parameters only. No change to output speed/acceleration bounds."""
from pathlib import Path
import numpy as np,torch as t
import warm,fast,stroke
t.set_num_threads(2)
ec=fast.central(t.tensor(np.random.default_rng(44095).random(400))).numpy()
for num,(e,g,s) in enumerate([(.90,.085,1.2),(.85,.085,1.2),(.8,.12,1.2),(.9,.16,1.2),(.85,.16,1.2)]):
    stroke.configure(6,True,e=e,gain=g)
    stroke.SLOPE=s
    r=warm.trial(z=.46,seed=329,log='pilot/alt'+str(num),coeff=ec)
    a=np.load('pilot/alt'+str(num)+'.npz')
    print(e,g,s, [(int(mask.sum()),int(sum(a['count'][mask]>=10)),int(sum(a['band'][mask]>=5))) for mask in [(ec>=x)&(ec<y) for x,y in zip([.58,.65,.7,.75,.8],[.65,.7,.75,.8,.91])]])
