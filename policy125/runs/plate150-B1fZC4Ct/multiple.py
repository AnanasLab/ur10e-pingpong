import json,numpy as np
from pathlib import Path
src=[json.loads(line) for line in open('repeat_accuracy.jsonl')]
print(len(src))
res=[]
for j,sample in enumerate(src[0]):
 out=dict(mode=sample['mode'],hz=sample['hz'],rate=round(sum(r[j]['sim'] for r in src)/sum(r[j]['elapsed'] for r in src),2),hits=[])
 for h in range(3):
    have=np.array([len(r[j]['hits'])>h for r in src])
    base=np.array([len(r[3]['hits'])>h for r in src])
    both=[r for r in src if min(len(r[3]['hits']),len(r[j]['hits']))>h]
    dt=np.abs([r[3]['hits'][h][0]-r[j]['hits'][h][0] for r in both])
    err=np.abs([r[3]['heights'][h-1]-r[j]['heights'][h-1] for r in both]) if h else [0.]
    p=lambda x:np.round(np.percentile(x,[50,95]),3).tolist() if len(x) else []
    out['hits'].append(dict(n=int(sum(have)),different=int(sum(base!=have)),dt_ms=p(dt),previous_height_mm=p(err)))
 res.append(out)
 print(out)
Path('multi.json').write_text(json.dumps(res,indent=2))
