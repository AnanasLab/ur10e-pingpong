from paired import *
import json
from types import SimpleNamespace
from collections import deque
from engine import Rally,BASE_LAG,CAL,FACE,SHIFT,SideDetections,Tracker,ctrl,Q,WIDTH
import adapt
from plate_ballistic import Ballistic as Raw
class Source:
 def read(self,t):
  while self.i<len(self.v):
   u=self.v[self.i]
   if u[0]+u[4]+.00223>t:break
   self.i+=1
   boxes=u[5:20].reshape(3,5).copy()
   if self.cal:boxes=virtual.align(boxes)
   yield u[0]+u[4]+.00223,u[0]+np.array(CAL['lag_seconds']),boxes
def one(args):
 path,mode=args
 data=np.load(path);v=data['vision'];s=data['rec'];hits=data['hits'][1:]
 r=Rally.__new__(Rally)
 r.source=Source();r.source.i=0;r.source.v=v;r.source.cal=mode==2
 r.filter=[adapt.Ballistic,virtual.Ballistic,virtual.Ballistic,Raw][mode](BASE_LAG-np.array(CAL['relative_lag_s']),FACE+SHIFT)
 r.player=SimpleNamespace(plan=None);r.history=deque(maxlen=80);r.epoch=0.;r.first=None;r.points=[]
 r.side=SideDetections();r.track=Tracker();next_t=1.2;out=[]
 jaw=ctrl.target(Q,WIDTH)[6]
 for k,row in enumerate(s):
  t=k*.008;age=t+1.2;t=age-1.2
  x=np.r_[s[k-1,1:7] if k else v[0,-6:],jaw]
  r.history.append((t,x))
  if age<next_t-.000001:continue
  next_t=max(next_t+1/60,age+.001)
  r.vision(x,t)
  if r.player.plan is not None:out.append([t,*r.player.plan[4]])
 out=np.array(out)
 errors=[]
 for h in hits:
  i=np.searchsorted(out[:,0],h[0]-.15,'right')-1
  e=np.full(2,np.nan)
  if i>=0 and h[0]-.15-out[i,0]<=.04:
   e=1000*(out[i,1:]+r.filter.origin[:2]-[np.interp(h[0],s[:,0],s[:,j]) for j in [13,14]])
  errors.append(e)
 return np.array(errors)
if __name__=='__main__':
 files=sorted(p for p in (work.parent/'j2_until').glob('s_*.npz') if 'actor' not in p.name)
 with Pool(6) as pool:
  tasks=[(p,m) for p in files for m in range(3)]+[(work.parent/'select_v8'/p.name,3) for p in files]
  res=pool.map(one,sorted(tasks,key=lambda a:-a[0].stat().st_size),chunksize=1)
  tab=dict(zip(sorted(tasks,key=lambda a:-a[0].stat().st_size),res))
 for m in range(4):
  e=np.vstack([tab[a] for a in tasks if a[1]==m])
  np.save(work/('error%d.npy'%m),e)
  print(m,len(e),np.isfinite(e[:,0]).sum(),np.nanmedian(e,0),np.nanpercentile(np.linalg.norm(e,axis=1),[50,95]))
