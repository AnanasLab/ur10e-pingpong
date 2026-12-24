from fusion import *
from choose import select
import csv
root=Path("twin_v2/left_v8")
FACE=np.array([.1,-1.03,.15708]);SHIFT=np.array([0,.05,.055])
source=Path("vision49_live/engine.py").read_text()
exec(source[source.index('def oversized'):source.index('class Tracker(')])
manual={(r[0],int(r[1])):p for r,p in zip(csv.reader(open(root/'grid.csv')),np.loadtxt(root/'manual.txt').reshape(-1,2)+[60,0]) if p[1]>0}
table=[];test=[];times=[]
for f in sorted(root.glob("cand-real-*.npz")):
 a=np.load(f);b=a["b"];p=a["pred"]
 raw=b[:,4:].reshape(-1,3,5)
 ts=b[:,1:4]-np.array([.070,.0673,.0805])
 alt=raw.copy();alt[:,1]=p[:,0]
 new=raw.copy()
 import time
 st=time.perf_counter()
 for i,row in enumerate(p):
  q=select(row,raw[i,2],ts[i,1]-ts[i,2])
  new[i,1]=q
 times.append((time.perf_counter()-st,len(p)))
 top=new.copy();top[top[:,1,4]<.25,1,4]=0
 low=(new[:,1,4]>0)&(new[:,1,4]<.25)
 new[low,1,4]=.25
 data=[]
 for det in [raw,alt,top,new]:
  side=SideDetections()
  data.append(np.stack([side.clean(t,v)[1] for t,v in zip(ts,det)]))
 ds=np.stack(data,axis=1)
 for i in range(len(ds)):
  if (f.name,i) in manual:
   xy=manual[f.name,i];test.append(np.stack([np.linalg.norm(ds[i,:,:2]-xy,axis=1),ds[i,:,4]]))
 seen=ds[:,:,4]>=.25
 # linear interpolation between two original high-confidence left centres
 mid=(ts[1:-1,1]-ts[:-2,1])/(ts[2:,1]-ts[:-2,1]+1e-10)
 good=(ts[2:,1]-ts[:-2,1]<.045)&(mid>0)&(mid<1)&(ds[:-2,1,4]>.5)&(ds[2:,1,4]>.5)
 pos=ds[:-2,1,:2]+(ds[2:,1,:2]-ds[:-2,1,:2])*mid[:,None]
 err=np.linalg.norm(pos[:,None,:]-ds[1:-1,:,:2],axis=2)
 interp=good[:,None]&seen[1:-1]
 table.append(np.stack([seen.sum(0), (seen&(raw[:,2,4:5]>=.45)).sum(0),interp.sum(0),(interp&(err>12)).sum(0),(interp&(err<=5)).sum(0),((seen[1:-1]&~seen[1:-1,1:2])&good[:,None]&(err<=5)).sum(0),((seen[1:-1]&~seen[1:-1,1:2])&good[:,None]&(err>12)).sum(0)]))
test=np.array(test);ok=test[:,1,:]>=.25
print(len(test),len(table),'n,time_us',sum(t[1] for t in times),1e6*sum(t[0] for t in times)/sum(t[1] for t in times))
print("manual hit10,err10+,miss",((test[:,0,:]<10)&ok).sum(0),((test[:,0,:]>=10)&ok).sum(0),(~ok).sum(0))
print("log,mp4,select,epipolar",np.sum(table,axis=0))
print("n improved",np.sum(np.array(table)[:,0,3]>np.array(table)[:,0,1]))
np.savez(root/'real_results.npz',test=test,table=table)

