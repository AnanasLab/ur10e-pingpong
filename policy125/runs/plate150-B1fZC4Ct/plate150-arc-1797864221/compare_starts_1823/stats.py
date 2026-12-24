import sys,numpy as np,json
from pathlib import Path
d=Path(sys.argv[1])
a=list(map(json.loads,open(d/(sys.argv[2]+'.jsonl'))))
for key in dict.fromkeys((r['kind'],r['tag'],r['mode']) for r in a):
 b=[r for r in a if (r['kind'],r['tag'],r['mode'])==key]
 def ok(h,n,skip=0):return len(h)>=n and all(.25<=z<=.35 for z in h[skip:n])
 hh=[r['heights'] for r in b]
 last=[np.max(np.abs(r['laterals'][-1])) for r in b if len(r['heights'])<10 and r['laterals']]
 print(key,len(b),'reached,ok,5_10',*[sum(len(h)>=i for h in hh) for i in [3,10]],*[sum(ok(h,i) for h in hh) for i in [1,3,10]],sum(ok(h,10,5) for h in hh),'unheld',sum(not r['held'] for r in b),'lateral',np.round(np.median(last)*1000,1) if last else '-',sum(v>.075 for v in last),'out',np.round(np.median([np.linalg.norm(r['speedout'][0][:2]) for r in b if len(r['speedout'])]),3))

