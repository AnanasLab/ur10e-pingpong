import json,numpy as np
from pathlib import Path
src=[json.loads(line) for line in open('narrow.jsonl')]
def col(k,j):return np.array([b[j].get(k,np.nan) for b in a])
def diff(k,j):return col(k,j)-col(k,-1)
def pct(v):return np.round(np.nanpercentile(abs(v),[50,95,100]),5).tolist()
report={}
for name,a in [('all',src),('slow',src[:24]),('fast',src[24:])]:
 print(name,len(a),'speed',np.round(np.percentile(col('speed',-1),[0,50,100]),3))
 report[name]=[]
 for j,v in enumerate(a[0]):
    row=dict(mode=v['mode'],hz=v['hz'],held=int(sum(col('held',j))),blocked=int(sum(col('blocked',j))),saturation=int(sum(col('sat',j))),contacts=int(np.isfinite(col('apex',j)).sum()),apex_mm=pct(diff('apex',j)),hit_ms=pct(diff('hit',j)),delta_e=pct(diff('cor',j)),vel_ms=pct(np.linalg.norm(diff('vel',j),axis=1)),spin=pct(np.linalg.norm(diff('spin',j),axis=1)),rate=round(sum(col('sim',j))/sum(col('elapsed',j)),2),steps=int(np.mean(col('steps',j))))
    report[name].append(row)
    if name=='all':print(*row.values())
    elif row['mode']=='narrow':print(row['hz'],row['apex_mm'],row['rate'])
Path('narrow_report.json').write_text(json.dumps(report,indent=2))
