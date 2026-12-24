from pathlib import Path
import numpy as np,json
a=[json.loads(s) for s in (Path(__file__).parent/'stats.jsonl').read_text().splitlines()]
for k in ['coarse','photo','sim','exact']:
 t=[x[k] for x in a if k in x];print(k,len(t), np.percentile(t,[50,90,100]).round(3) if t else '-',sum(v<1 for v in t),sum(v<1.5 for v in t))
for x in a[-8:]:print(x['name'],*[round(x.get(k,-1),2) for k in ['coarse','photo','sim','exact']])
