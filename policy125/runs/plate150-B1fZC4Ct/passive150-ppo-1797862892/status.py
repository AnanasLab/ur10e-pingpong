import json
from pathlib import Path
import numpy as np
def rows(f):
    if not Path(f+'.jsonl').exists():return []
    return [json.loads(r) for r in Path(f+'.jsonl').read_text().splitlines() if r.endswith('}')]
a=rows('metrics');val=rows('validation');data=rows('training')
print('latest',a[-1])
print('eval',[(r['update'],r['n'],r['raw_hits'],r['first_apex_cm'],r['apices_25_35'],r['ten_in_band']) for r in a if r['phase']=='eval'][-4:])
print('train',len(data),'accepted',sum(r['lead']!=None for r in data),'early',sum(r['early'] for r in data),'blocked',sum(r['blocked']>0 for r in data),'delays',np.percentile([r['lead'] for r in data if r['lead'] is not None],[0,50,100]))
print('rgb',rows('rgb')[-2:])
print('max change',max(np.max(abs(np.load('last.npz')[k]-np.load('initial.npz')[k])) for k in np.load('initial.npz').files))
