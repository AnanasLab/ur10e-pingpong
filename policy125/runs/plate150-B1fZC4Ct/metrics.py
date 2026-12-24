import numpy as np,json
from pathlib import Path
import sys
a=[json.loads(line) for line in Path(sys.argv[1] if len(sys.argv)>1 else 'converge.jsonl').read_text().splitlines()]
print(len(a))
ref=-2
def col(k,j):return np.array([b[j].get(k,np.nan) for b in a])
def diff(k,j):return col(k,j)-col(k,ref)
def pct(v):return '%.5g/%.5g'%tuple(np.nanpercentile(abs(v),[50,95]))
def norm(keys,j):return np.linalg.norm([diff(k,j) for k in keys],axis=0)
print('mode Hz ok e Δe Δtarget Δv Δspin Δhit_ms max_depth_mm ΔZmm sim_sec_per_sec steps')
for j,v in enumerate(a[0]):
 print(v['mode'],v['hz'],int(sum(col('ok',j))),pct(col('cor',j)),pct(diff('cor',j)),pct(col('cor',j)-col('e',j)),pct(norm(['vx','vy','vz'],j)),pct(norm(['spin_x','spin_y','spin_z'],j)),pct(diff('hit',j)),pct(col('penetration',j)),pct(diff('z',j)*1000),round(sum(col('sim',j))/sum(col('elapsed',j)),2),round(np.mean(col('steps',j))))
print('duration, ms',pct(col('contact_ms',ref)))
