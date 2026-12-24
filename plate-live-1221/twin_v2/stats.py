import numpy as np,csv,sys
def stats(fn):
 a=np.genfromtxt('twin_v2/'+fn,delimiter=',',names=True)
 for mu,k in sorted(set(zip(a['mu'],a['keep']))):
  r=a[(a['mu']==mu)&(a['keep']==k)]
  if len(r)!=20:continue
  err=np.hypot(r['x'],r['y'])
  print(mu,k,'med,p90,avg',np.round([np.median(err),np.percentile(err,90),np.mean(err)],2),'each',err.round(1))
for f in sys.argv[1:]:stats(f)
