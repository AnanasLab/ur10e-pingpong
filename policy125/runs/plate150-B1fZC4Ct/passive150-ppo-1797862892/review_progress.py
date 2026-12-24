import json,numpy as np,sys
from pathlib import Path
def data(path):return [json.loads(r) for r in Path(path+'.jsonl').read_text().splitlines() if r.endswith(('}',']'))]
def line(rows):
 def count(f):return sum(f(r) for r in rows)
 def z(k):return np.array([100*r['heights'][k] for r in rows if len(r['heights'])>k])
 def occ(k):return count(lambda r:len(r['heights'])>k and .25<=r['heights'][k]<=.35)
 hz=[r['heights'] for r in rows]
 def avg(f):return round(np.mean([f(r) for r in rows]),3)
 print(len(rows),'return',avg(lambda r:r['ret']),'raw',avg(lambda r:r['hits']),'mean heights',[(len(z(k)),round(float(z(k).mean()),2) if len(z(k)) else None,occ(k)) for k in range(3)],'all band',sum(.25<=v<=.35 for t in hz for v in t),'start2x',sum(len(t)>=2 and all(.25<=v<=.35 for v in t[:2]) for t in hz),'any2x',sum(any(.25<=v<=.35 and .25<=w<=.35 for v,w in zip(t,t[1:])) for t in hz),'any3x',sum(any(all(.25<=v<=.35 for v in t[j:j+3]) for j in range(len(t)-2)) for t in hz))
v=data('validation')
for u in sorted(set(r['update'] for r in v))[-6:]:
 print('eval',u,end=' ');line([r for r in v if r['update']==u and r['seed']<80020])
t=data('training')
for a in [t[:400],t[-400:]]:print('train',a[0]['update'],a[-1]['update'],end=' ');line(a)
for path in sys.argv[1:]:
 a=data(path+'/paired')
 print(path,(Path(path)/'update').read_text(),len(a))
 if not a:continue
 for w in zip(*a):
    line(w)
    print('plate cm/s at hits',[np.round(np.percentile([r['at_hits'][j][0]*100 for r in w if len(r['at_hits'])>j],[10,50,90]),2).tolist() for j in [0,1]])
 rng=np.random.default_rng(42)
 for f in [lambda r:sum(.25<=v<=.35 for v in r['heights']),lambda r:100*(r['heights']+[0])[0],lambda r:r['ret']]:
    diff=np.array([f(y)-f(x) for x,y in a])
    print('better/equal/worse',sum(diff>0).item(),sum(diff==0).item(),sum(diff<0).item(),'delta',np.round(diff.mean(),3),'95%',np.round(np.percentile(rng.choice(diff,(10000,len(a))).mean(1),[2.5,97.5]),3))
