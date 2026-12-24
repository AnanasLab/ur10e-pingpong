import csv, numpy as np,sys,time
from pathlib import Path
folder=Path('twin_v2/real_yolo/calibration')
sys.path.insert(0,str(folder.parent))
import lag
from adapt import Ballistic
from truth import read
a=list(csv.DictReader(open(folder/'test-adapt.csv')))
b=list(csv.DictReader(open(folder.parent/'lag-forecast.csv')))
assert len(a)==len(b)==670
for u,v in zip(a,b):
 assert u['session']==v['session'] and float(u['t_s'])==float(v['time_s'])
 assert np.isclose(float(u['old_error_mm']),float(v['new_xy_mm']),atol=.0001,equal_nan=True)
k=max(range(len(a)),key=lambda i:float(a[i]['old_error_mm']))
print(a[k])
timings=[]
class Timed(Ballistic):
 def push(self,rays,hit):
  t=time.perf_counter()
  v=super().push(rays,hit)
  timings.append(time.perf_counter()-t)
  return v
lag.Ballistic=Timed
n=a[k]['session']
raw,t,ep,st=read(n)
raw[:,0]+=.00223
boxes=raw[:,4:].reshape(-1,3,5).copy()
boxes[:,1]=np.load(folder.parent/('boxes-'+n+'.npy'),mmap_mode='r')[:,1,0]
z,_=lag.forecast(boxes,raw,st,ep)
print('new push ms',len(timings),np.percentile(timings,[50,95,99,100])*1000)
print('tail at 76',z[(z[:,0]>75.88)&(z[:,0]<75.95)].round(4))
with open(folder/'per-series.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['session','n','old_median_mm','new_median_mm','old_p95_mm','new_p95_mm','old_max_mm','new_max_mm'])
 for n in lag.sessions:
  q=np.array([[float(v['old_error_mm']),float(v['new_error_mm'])] for v in a if v['session']==n and np.isfinite(float(v['new_error_mm']))])
  writer.writerow([n,len(q)]+(list(np.percentile(q,[50,95,100],axis=0).ravel()) if len(q) else ['']*6))
