import json,numpy as np
from pathlib import Path
w=Path(__file__).parent
for n,mesh in [('stats','contact'),('shift','offset')]:
 if not (w/f'{n}.jsonl').exists():continue
 geo=json.load(open(w/f'{mesh}.json'))
 a=[json.loads(s) for s in (w/f'{n}.jsonl').read_text().splitlines()]
 print(n,len(a))
 a=[x for x in a if not geo[x['name'].removeprefix('s_')]['hit']]
 print('admissible',len(a))
 for k in ['coarse','photo','sim','exact']:
  t=[x[k] for x in a if k in x];print(k,len(t), np.percentile(t,[50,90,100]).round(3) if t else '-',sum(v<1 for v in t),sum(v<1.5 for v in t))
 print('fails',[(x['name'],x.get('error',x.get('simerror'))) for x in a if 'sim' not in x])
