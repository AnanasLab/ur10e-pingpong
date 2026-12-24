import numpy as np,json,csv
from pathlib import Path
def tail(x):
 n=x.shape[-1]/20
 k=int(n)
 a=np.partition(x,-k-1,axis=-1)
 return (a[...,-k:].sum(axis=-1)+(n-k)*a[...,-k-1])/n
def metrics(k):
 a=np.load(k+'-data.npz');x=a['x'];t=a['w'][:,86].astype(float)
 assert np.isfinite(t).all() and len(x)==8192 and np.array_equal(x[:,[15,24,25]],ref[:,[15,24,25]])
 return x,t
ref=np.load('ref.npy')
b,v=metrics('free_best')
assert np.array_equal(b[:,1],ref[:,1])
rows=[]
for k in ['free_best','../../j2_v9/check/final','best','final','step000500','step001000']:
 if not Path(k+'-data.npz').exists():continue
 x,t=metrics(k)
 n=x[:,1];ok=(n==100)&(b[:,1]==100)
 print(k,'diff matched survivors',ok.sum(),np.round([tail(t[ok])-tail(v[ok]),np.median(x[ok,29]/b[ok,29]-1)*100],4))
 d=dict(tag=k,mean=n.mean(),ten=sum(n>=10),hundred=sum(n==100),clean=sum((n==100)&(x[:,23]==0)),p50=np.median(t),p95=np.percentile(t,95),p99=np.percentile(t,99),cvar95=tail(t),max=t.max(),band_median=np.median(x[ok,29]),M95=np.percentile(x[:,34],95),F95=np.percentile(x[:,35],95),wins=sum((n==100)&(b[:,1]<100)),losses=sum((n<100)&(b[:,1]==100)))
 if k in ('best','final'):
  rng=np.random.default_rng(8122);ci=[]
  for _ in range(50):
   i=rng.integers(0,len(n),size=(40,len(n)))
   ci.append(np.stack([tail(t[i])-tail(v[i]),(n[i]-b[i,1]).mean(1),((n[i]==100)*1-(b[i,1]==100)*1).sum(1)],1))
  print('95 CI dCVaR dmean dn100',np.percentile(np.vstack(ci),[2.5,97.5],axis=0).round(4))
 rows.append({key:round(float(val),5) if key!='tag' else val for key,val in d.items()})
with open("compare.csv","w") as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(Path('compare.csv').read_text())

