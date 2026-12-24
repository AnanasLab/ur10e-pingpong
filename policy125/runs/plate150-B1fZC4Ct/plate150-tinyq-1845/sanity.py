from train150 import *
from architecture import pretrained
from tiny import evaltiny
import torch as t
m=pretrained('j9u64.npz')
z={k:p.detach().numpy().copy() for k,p in m.named_parameters()}
print('loaded',sum(w.size for k,w in z.items() if not k.startswith('5.')), 'head',z['5.weight'].shape)
np.savez('zero.npz',**z)
a=rollout((91321,z,0.,365,True))
print(a[0].shape,a[-1]['heights'],a[-1]['motion'])
with t.no_grad():
    m[5].weight.normal_(std=.01)
    m[5].bias.normal_(std=.01)
v=evaltiny(a[0],{k:p.detach().numpy() for k,p in m.named_parameters()})
delta=np.max(abs(m(t.tensor(a[0])).detach().numpy()-v))
print('export_delta',delta)
assert delta<1e-4
