import numpy as np,json
a=[json.loads(line) for line in open('moving.jsonl')]
def col(k,j):return np.array([b[j].get(k,np.nan) for b in a])
def diff(k,j):return col(k,j)-col(k,-1)
def pct(v):return np.round(np.nanpercentile(abs(v),[50,95]),5).tolist()
print(len(a),col('speed',-1)[:4])
for j,v in enumerate(a[0]):
 print(v['mode'],v['hz'],int(sum(col('held',j))),int(sum(col('blocked',j))),int(sum(col('sat',j))),int(np.isfinite(col('apex',j)).sum()),pct(diff('apex',j)),pct(diff('hit',j)),pct(diff('cor',j)),pct(np.linalg.norm(diff('vel',j),axis=1)),pct(np.linalg.norm(diff('spin',j),axis=1)),round(sum(col('sim',j))/sum(col('elapsed',j)),2))
