import numpy as np,json
from pathlib import Path
a=[json.loads(line) for line in Path('validation.jsonl').read_text().splitlines()]
def col(k,j):return np.array([b[j].get(k,np.nan) for b in a])
def diff(k,j):return col(k,j)-col(k,-2)
def pct(v):return np.round(np.nanpercentile(abs(v),[50,95]),6).tolist()
report=[]
for j,v in enumerate(a[0]):
 out=dict(mode=v['mode'],hz=v['hz'],runs=len(a),bad=int(sum(col('cor',j)>1)),cor=pct(col('cor',j)),err_target=pct(col('cor',j)-col('e',j)),err_cor=pct(diff('cor',j)),err_v=pct(np.linalg.norm([diff(k,j) for k in ['vx','vy','vz']],axis=0)),err_spin=pct(np.linalg.norm([diff(k,j) for k in ['spin_x','spin_y','spin_z']],axis=0)),err_time_ms=pct(diff('hit',j)),err_height_mm=pct(diff('apex',j)*1000),rate=round(sum(col('sim',j))/sum(col('elapsed',j)),2),ticks=round(np.mean(col('steps',j))))
 report.append(out)
 print(*out.values())
print('duration, ms',pct(col('contact_ms',-2)))
Path('frequency.json').write_text(json.dumps(report,indent=2))
