"""Select a load-regularised update on training trajectories, before independent validation."""
import json,numpy as np,sys
from fit import *
rows=[x for x in map(json.loads,open('phase_search.jsonl')) if x['amp'] and x['seed']<530400]
load=np.array([np.median([np.linalg.norm(r['load_rms'][:3]) for r in rows if r['axis']==j]) for j in range(6)])
cost=load/load.min()
def loadfile(s):
    with np.load(s+'.npz') as z:return dict(z)
def mix(c,p,l):
    out=dict(c)
    for k in (W,B):
        blend=1/(1+l*(cost**2-1))
        if k==W:blend=blend[:,None]
        out[k]=(out[k]+blend*(p[k]-out[k])).astype(np.float32)
    return out
if __name__=='__main__':
    source=loadfile('startfit')
    models=[loadfile(sys.argv[1]),source]
    ids=[sys.argv[1],'startfit']
    for name in sys.argv[2:]:
        q=loadfile(name)
        for l in [0.,.04,.2,1.]:
            models.append(mix(source,q,l));ids.append((name,l))
    print('costs measured',cost,flush=True)
    with Pool(10) as pool:
        out=list(zip(*pool.imap(trial,[(k,models) for k in range(8204000,8204040)])))
    ranked=[]
    for i,rs in enumerate(out):
        u=summary(rs)
        print(ids[i],mini(u),u['band'],round(score(u),2),flush=True)
        ranked.append(score(u))
        with open('mix.jsonl','a') as f:print(json.dumps(dict(id=ids[i],summary=u,score=ranked[-1])),file=f)
    j=int(np.argmax(ranked))
    print('selected',ids[j],flush=True)
    np.savez('blend.npz',**models[j])

