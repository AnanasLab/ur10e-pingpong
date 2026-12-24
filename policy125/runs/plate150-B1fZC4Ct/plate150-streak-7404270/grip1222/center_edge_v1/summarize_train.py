from pathlib import Path
import numpy as np,json,csv
v=[json.loads(line) for line in open('history.jsonl')]
finish=v[-1]
assert finish['phase']=='finished'
with open('training.csv','w') as f:
 keys='update elapsed best n mean ten ten_ge25 good median_cm moment force jerk ret'.split()
 w=csv.writer(f);w.writerow(keys)
 for r in v:
  if r['phase']=='validation':w.writerow([r[k] for k in keys])
print(finish)
models=['start','best','final']
a=np.stack([np.load(m+'.longtest.npy') for m in models])
assert np.isfinite(a).all() and (a[:,:,0]==1).all()
assert np.all(a[:,:,[15,24,25]]==a[0,:,[15,24,25]].T)
with open('survival.csv','w') as f:
 w=csv.writer(f);w.writerow(['n']+models)
 for i in range(1,51):w.writerow([i,*np.sum(a[:,:,1]>=i,1)])
with open('independent.csv','w') as f:
 w=csv.writer(f);w.writerow('model step mean_capped50 n n10 n25 n50 over25cm_pct edge_pct edge10_pct first_edge_pct mean_extent_mm force moment jerk diff_vs_start ci_low ci_high'.split())
 for label,step,x in zip(models,[0,finish['best'],finish['update']],a):
  z=x[:,1];counts=[int((z>=i).sum()) for i in [10,25,50]]
  d=z-a[0,:,1];ci=1.96*d.std()/len(z)**.5
  stats=[x[:,2].sum()/z.sum()*100,x[:,18].sum()/x[:,16].sum()*100,x[:,21].sum()/x[:,22].sum()*100,x[:,19].sum()/(x[:,16]>0).sum()*100,x[:,17].sum()/x[:,16].sum()*1000,*np.median(x[:,[11,10,12]],axis=0),d.mean(),d.mean()-ci,d.mean()+ci]
  w.writerow([label,step,round(z.mean(),3),len(z),*counts,*np.round(stats,4)])
  print(label,counts,stats)

