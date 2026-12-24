import sys
sys.path.insert(0,'vision49_live')
import engine,candidate,numpy as np,json
from types import SimpleNamespace
from pathlib import Path
from collections import deque
from plate import Q,WIDTH,SHIFT,FACE,ctrl
jaw=ctrl.target(Q,WIDTH)[6]
class Feed:
 def read(self,t):
  while self.i<len(rows) and rows[self.i,0]<=t:
   a=rows[self.i];self.i+=1
   yield a[0],a[1:4],a[4:].reshape(3,5)
def replay(m,filter_cls):
 r=m.Rally.__new__(m.Rally)
 r.source=Feed();r.source.i=0;r.epoch=0.;r.side=m.SideDetections();r.history=deque(maxlen=80);r.points=[];r.first=None
 r.track=m.Tracker();r.player=SimpleNamespace()
 r.filter=filter_cls(m.BASE_LAG-np.array(m.CAL['relative_lag_s']),FACE+SHIFT)
 last=-1.;result=[];first=None;vs=[]
 for k,tm in enumerate(times):
  if tm<0:continue
  x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
  if k and s[k,1]==s[k-1,1] and s[k,1]>0 and tm-last<.0166:continue
  if k and s[k,1]==0 and k%2:continue
  last=tm;r.vision(x,tm)
  if r.filter.plan is not None:
   pos,v,stamp,cross,dest,incoming=r.filter.plan
   if first is None:first=r.first.copy()
   result.append([tm,r.filter.flight,stamp,cross,*dest,*v,incoming])
 points=np.array(r.points).reshape(-1,5)
 return np.array(result).reshape(-1,10),points,first,getattr(r.filter,'recovered',[])
root=Path(__file__).parent/'strict'
for d in sorted(Path('logs').glob('real-*'),reverse=True):
 if not all((d/f).exists() for f in ('rally.npz','epoch.txt','detections.bin')):continue
 a=np.load(d/'rally.npz');s=a['steps'];fc=a.get('forecasts',[])
 if not len(fc):continue
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=float((d/'epoch.txt').read_text());rows=rows[rows[:,0]>=0]
 times=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0])
 old,_,_,_=replay(engine,engine.Ballistic)
 new,p,_,r=replay(engine,candidate.Ballistic)
 def show(x):
  if not len(x):return None
  return (int(x[-1,1]),int(np.max(abs(x[:,4:6]))*1000),int((np.max(abs(x[:,4:6]),1)>.2).sum()))
 print(d.name,show(fc),show(old),show(new),[(n,round(float(t),3),j) for n,t,j in r],flush=True)
 np.savez(root/(d.name+'.npz'),old=old,new=new,p=p,fc=fc,rec=r)
