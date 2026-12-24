from cudaenv import *
lib,_=settings()
for tag in ('g2057best','c2057best','g2057last'):
 z=t.load(tag+'.pt',weights_only=True,map_location='cpu')
 print('fixed',tag,z.get('update',z.get('step')),z.get('samples',z.get('steps')))
 if tag.startswith('g'):np.savez(tag+'.npz',**{k:v.numpy() for k,v in z['model'].items()})
 else:assert all(np.array_equal(v.numpy(),np.load(tag+'.npz')[k]) for k,v in z['model'].items())
 validate(lib,network(tag+'.npz'),tag)
