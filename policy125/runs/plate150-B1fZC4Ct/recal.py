import numpy as np,json
from pathlib import Path
src=Path('stiff.csv')
old=Path('legacy_stiff.csv')
if not old.exists():old.write_bytes(src.read_bytes())
d,e=np.loadtxt(old,delimiter=',').T
a=[json.loads(line)[8] for line in open('flight.jsonl')]
est=np.interp([r['e'] for r in a],e[::-1],d[::-1])
q=np.polyfit(est,[r['cor'] for r in a],2)
grid=np.arange(100,375,5)
np.savetxt('local24.csv',np.c_[grid,np.polyval(q,grid)],delimiter=',')
print(q)
