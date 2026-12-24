from fit import *
from collections import Counter
import os
def evaluate(job):
    k,keys=job
    out=[]
    for key in keys:
        _,a,r,x=rollout((k,weights[key],0.,365,True))
        x['maxgoal']=np.abs(a).max(0).tolist() if len(a) else []
        out.append(x)
    return out
if __name__=='__main__':
    keys=sys.argv[3:]
    weights={k:dict(np.load(k+'.npz')) for k in keys}
    start,n=map(int,sys.argv[1:3])
    with Pool(int(os.environ.get('CPUS',8))) as pool:
        results=list(zip(*pool.imap(evaluate,[(k,keys) for k in range(start,start+n)])))
    for k,data in zip(keys,results):
        p=Path(k+'.v'+str(start)+'.jsonl')
        with p.open('w') as f:
            for x in data:print(json.dumps(x),file=f)
        print(k,mini(summary(data)), 'band',summary(data)['band'],Counter(len(x['heights']) for x in data),'n>=3 band',sum(len(x['heights'])>=3 and all(.25<=h<=.35 for h in x['heights'][:3]) for x in data),'j deg',np.round(np.degrees(np.median([x['maxgoal'] for x in data if x['maxgoal']],0)),2),'blocked',sum(bool(x['blocked']) for x in data),'held',sum(x['held'] for x in data))
        print('longest',max([(len(x['heights']),sum(.25<=v<=.35 for v in x['heights']),x['seed'],[round(100*z,1) for z in x['heights']]) for x in data]))

