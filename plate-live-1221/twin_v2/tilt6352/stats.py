from pathlib import Path
import numpy as np,csv,sys
def parse(p,deg):
 with np.load(p) as a:
  i=int(p.name[:3]);par=a['par'];h=a['h']*100; hits=a['hits'];n=min(len(h),max(len(hits)-1,0))
  assert str(a['tag'])=='6352'
  xy=hits[1:n+1,1:3]*1000 if n else np.empty((0,2))
  bad=np.flatnonzero(np.max(abs(xy),axis=1)>75)
  n=int(bad[0]) if bad.size else n
  xy=xy[:n];h=h[:n];r=np.linalg.norm(xy,axis=1)
  return [i,deg,n,*([np.median(h),min(h),sum(h<25),np.median(r),np.percentile(r,95),75-abs(xy).max(),np.sqrt(np.mean(np.sum((xy-xy.mean(0))**2,1))),*xy.mean(0)] if n else [None]*9),par[-1],par[-2]]
data=[]
for i in [3,6,9,12,19,22,25,28,35,38,41,44,51,54,57,60,67]:
 data.append(parse(Path(f'../pairs100/{i:03}-80.npz'),2.784794))
for p in sorted(Path('.').glob('*.npz')):
 deg=int(p.stem.split('_')[1])/100
 if deg>=0:data.append(parse(p,deg))
if 'csv' in sys.argv:
 w=csv.writer(sys.stdout,lineterminator='\n');w.writerow('id angle_deg active h50_cm min_h_cm under25 r50_mm r95_mm min_edge_mm spread_mm x_mm y_mm e mu'.split())
 for r in data:w.writerow([round(float(x),6) if x is not None else '' for x in r])
else:
 for g in sorted(set(r[1] for r in data)):
  a=[r for r in data if r[1]==g];v=[r for r in a if r[2]==100]
  print(g,len(v),'/',len(a),'fail',[r[2] for r in a if r[2]<100], 'r50,95,edge',np.round(np.median([r[6:9] for r in v],axis=0),1) if v else '-')
