import torch as t,numpy as np,sys,json
name=sys.argv[1]
state=t.load(name+'.pt',weights_only=True,map_location='cpu')
z=state['model']
np.savez(name+'.npz',**{k:v.numpy() for k,v in z.items()})
initial=np.load('start.npz')
assert set(initial.files)==set(z) and all(t.isfinite(x).all() for x in z.values())
assert all(np.any(z[k].numpy()!=initial[k]) for k in ('cross','0.q.weight','5.actor.weight','5.log_std'))
print(name,state['step'],state['samples'])

