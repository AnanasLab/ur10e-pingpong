exec(open("probe.py").read().split(" for v")[0]+' pass\n')
from collections import Counter
with closing(c.Guard()) as g:
 for u in np.linspace(0,1,13):
  x=start+u*(target-start); print(round(u,2),g.path(x,x),np.round(1000*np.array(g.inspect(x,.1)),2))
 rng=np.random.default_rng(42)
 results=[]
 counts=Counter()
 mids=rng.uniform([60,-99,62,1,-89,1],[110,-33,130,134,105,182],(10000,6))
 for v in mids:
  m=np.r_[np.radians(v),start[6]]
  why=g.path(start,m) or g.path(m,target)
  counts[why]+=1
  if not why:
   results.append(v)
   if len(results)==10:break
 print(counts.most_common(9));print(np.round(results,2))
 for j4 in [0,20,45,65,90,110,134]:
  a=start.copy();a[3:5]=np.radians([j4,0]);print(j4,g.path(a,a))

