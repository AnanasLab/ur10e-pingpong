from guard import *
from collections import Counter
import json
def full(q,pre=180):
    return np.concatenate([q,np.full(q.shape[:-1]+(1,),c.a_table[pre])],-1)
def edge(a,b):
    reasons=Counter(g.path(x,y) for x,y in zip(a.reshape(-1,7),b.reshape(-1,7)))
    print('paths',reasons,flush=True)
    return dict(reasons)
report={}
f=np.load('grid.npz')
q=full(f['q']).reshape(9,9,9,9,7)
print('limits',c.MIN,c.MAX)
for i in [1,2,3]:
    a=q.swapaxes(1,i)
    report['xyz'[i-1]]=edge(a[:,:-1],a[:,1:])
report['tilt']=edge(np.broadcast_to(q[0],q[1:].shape),q[1:])
r=np.load('rays.npz')
for name in ['','old']:
    b=np.load('rays_blade.npy') if not name else np.zeros((12,110,2))+10
    h=np.load('raysg.npz')['g' if not name else 'old']
    k=r[name+'k']&(h>=.01).all(-1)&(b>=[.01,.005]).all(-1)
    w=full(r[name+'q'],226 if name else 180)
    counts=[]
    for j in range(12):
        start=full(q[0,4,4,4,:6] if not name else np.array(json.load(open('old.json'))),226 if name else 180)
        n=0
        for i in range(110):
            reason=g.path(start,w[j,i])
            if not k[j,i] or reason:break
            n+=1;start=w[j,i]
        print(name,j,n,reason,h[j,i],b[j,i],flush=True)
        counts.append(n)
    report['reach'+name]=counts
json.dump(report,open('edges.json','w'),indent=2)
g.close()
