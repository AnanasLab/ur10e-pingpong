from pathlib import Path
import numpy as np,sys,csv
def read(p):
 with np.load(p) as a:
  h=a['h']*100;hits=a['hits'];tag=str(a['tag']);par=a['par']
  n=min(len(h),max(len(hits)-1,0))
  xy=hits[1:n+1,1:3]*1000 if n else np.empty((0,2))
  bad=np.flatnonzero(np.max(abs(xy),axis=1)>75)
  n=int(bad[0]) if bad.size else n
  return tag,par,xy[:n],h[:n]
def stats(x):
 if not len(x):return [None]*5
 return [np.sqrt(np.mean(np.sum((x-x.mean(0))**2,1))),np.linalg.norm(x.mean(0)),np.percentile(np.linalg.norm(x,axis=1),95),75-abs(x).max(),np.sqrt(np.mean(np.sum(x*x,1)))]
pairs=[]
for i in range(100):
 ps=[Path(f'{i:03}-{m}.npz') for m in (80,90)]
 if all(p.exists() for p in ps):
  a,b=[read(p) for p in ps]
  assert a[0]==b[0] and np.array_equal(a[1],b[1])
  pairs.append((i,a,b))
if 'csv' in sys.argv:
 w=csv.writer(sys.stdout,lineterminator='\n')
 w.writerow('pair tag ms x_m y_m z_m vx vy vz spin_x spin_y spin_z mu e n h_med_cm h_min_cm under25 spread_mm bias_mm r95_mm min_edge_mm rms_mm first10_spread_mm first10_bias_mm'.split())
 for i,a,b in pairs:
  for ms,(tag,par,x,h) in zip([80,90],[a,b]):
   r=[i,tag,ms,*par,len(x),np.median(h) if len(h) else None,min(h,default=None),sum(h<25),*stats(x),*(stats(x[:10])[:2] if len(x)>=10 else [None,None])]
   w.writerow([round(float(v),6) if isinstance(v,(float,np.floating)) else v for v in r])
elif 'points' in sys.argv:
 for i,a,b in pairs:
  for ms,(_,_,x,h) in zip([80,90],[a,b]):
   print(i,ms,','.join(f'{v:.2f}' for v in np.c_[x,h].flatten()))
else:
 print('pairs',len(pairs),'files',len(list(Path('.').glob('*.npz'))))
 for t in (10,100):
  d=np.asarray([[len(a[2])>=t,len(b[2])>=t] for i,a,b in pairs])
  vals=np.asarray([[stats(a[2][:t]),stats(b[2][:t])] for i,a,b in pairs if min(len(a[2]),len(b[2]))>=t])
  print(t,d.sum(0),len(vals),np.median(vals,axis=0).round(2) if len(vals) else '')
