from cudaenv import *
import sys
lib,fit=settings()
tag=sys.argv[1]
state=t.load(tag+'.pt',weights_only=True,map_location='cpu')
print('fixed',tag,state['step'],state['samples'])
np.savez(tag+'.npz',**{k:v.numpy() for k,v in state['model'].items()})
for path in sys.argv[2:]+[tag]:
    net=network(path+'.npz')
    validate(lib,net,path)
assert any((p.detach().cpu()!=state['model'][k]).any() for k,p in network('cpu_at_launch.npz').named_parameters())

