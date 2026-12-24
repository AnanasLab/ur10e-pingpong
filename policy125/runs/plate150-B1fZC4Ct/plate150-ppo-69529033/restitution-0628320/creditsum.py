from pathlib import Path
import numpy as np,json
root=Path(__file__).parent
rows=[json.loads(l) for l in open(root/'credit.jsonl') if l.endswith('}\n')]
base=list(map(json.loads,open(root/'tiny-floor85-40.jsonl')))
print('n, identical',len(rows),sum(x['standard']['heights']==y['heights'] and x['standard']['ret']==y['ret'] for x,y in zip(rows,base)))
for name in ['standard','wrist','gain2','gain5','gain10']:
    a=[x[name] for x in rows]
    print('max reward accounting err',max(abs(sum(x['scores'])-sum(x['charges'])-x['ret']) for x in a))
    print(name,'impacted',sum('v' in x for x in a),'first speed',round(float(np.median([x['v'] for x in a if 'v' in x])),4),'height',round(float(np.mean([x['heights'][0]*100 for x in a if x['heights']])),2),'hits',np.mean([x['hits'] for x in a]),'blocked',sum(x['blocked']>0 for x in a))
    print('full return',np.mean([x['ret'] for x in a]).round(3),'1st score cost return',np.mean([np.array([sum(x['first_score']),sum(x['first_cost']),sum(x['first_score'])-sum(x['first_cost'])]) for x in a],axis=0).round(3),'1st charges',np.mean([x['first_cost'] for x in a],axis=0).round(4),'1st terms',np.mean([x['first_score'] for x in a],axis=0).round(4))

