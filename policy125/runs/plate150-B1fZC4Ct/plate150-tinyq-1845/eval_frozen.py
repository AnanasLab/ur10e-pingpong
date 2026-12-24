from pathlib import Path
import numpy as np,json,sys
from multiprocessing import Pool
from roll150 import rollout
from train150 import metrics
import roll150 as w
import arc150
def frozen(key):
    with np.load(key+'.npz') as z:return dict(z)
def run(seed):
    return rollout((seed,weights,0.,365,True))[-1]
if __name__=='__main__':
    name=sys.argv[1]
    if name=='arc32':
        class Arc32(arc150.Player):
            def goal(self,raw):
                return super().goal(raw.astype(np.float32))
        w.Player=Arc32;w.forward=arc150.forward
        weights=list(frozen('post').values())
    else:
        weights=frozen(name)
    with Pool(6) as pool,open(name+'.trials.jsonl','w') as f:
        rows=[]
        for r in pool.imap(run,range(91320,91380)):
            print(json.dumps(r),file=f,flush=True)
            rows.append([r])
    m=metrics(rows)
    m['sat']=sum(r[0]['sat']>0 for r in rows)
    print(json.dumps(m))
    Path(name+'.summary.json').write_text(json.dumps(m,indent=2))
    if name=='arc32':
        base=list(map(json.loads,open('neutral.jsonl')))[:60]
        print('exact',sum(r[0]['heights']==v['heights'] for r,v in zip(rows,base)))

