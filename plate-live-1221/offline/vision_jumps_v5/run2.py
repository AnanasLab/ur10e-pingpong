import sys
sys.path.insert(0,'vision49_live')
import original,robust as candidate,numpy as np,json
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
def replay(m):
 r=m.Rally.__new__(m.Rally)
 r.source=Feed();r.source.i=0;r.epoch=0.;r.side=m.SideDetections();r.history=deque(maxlen=80);r.points=[];r.first=None
 r.track=m.Tracker();r.player=SimpleNamespace()
 r.filter=m.Ballistic(m.BASE_LAG-np.array(m.CAL['relative_lag_s']),FACE+SHIFT)
 result=[];first=None;vs=[]
 for k,tm in enumerate(times):
  if tm<0:continue
  x=np.r_[s[k,3:9],jaw];r.history.append((tm,x))
  if k and s[k,1]==s[k-1,1] and s[k,1]>0:continue
  if k and s[k,1]==0 and k%2:continue
  r.vision(x,tm)
  if r.filter.plan is not None:
   pos,v,stamp,cross,dest,incoming=r.filter.plan
   if first is None:first=r.first.copy()
   result.append([tm,r.filter.flight,stamp,cross,*dest,*v,incoming])
 points=np.array(r.points).reshape(-1,5)
 return np.array(result).reshape(-1,10),points,first,getattr(r.side,'size',0)
root=Path(__file__).parent
for d in sorted(Path('logs').glob('real-*'),reverse=True):
 if not all((d/f).exists() for f in ('rally.npz','epoch.txt','detections.bin')):continue
 a=np.load(d/'rally.npz');s=a['steps'];fc=a.get('forecasts',[])
 rows=np.fromfile(d/'detections.bin').reshape(-1,19);rows[:,:4]-=float((d/'epoch.txt').read_text());rows=rows[rows[:,0]>=0]
 if not len(s) or not len(rows):continue
 times=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0] if len(fc) else 1.216)
 out=[]
 ref=np.load(root/'results'/(d.name+'.npz'));kw={'fc':fc,'old':ref['old'],'ptsold':ref['ptsold']}
 for name,m in [('new',candidate)]:
  b,p,f,n=replay(m)
  kw[name]=b;kw['pts'+name]=p
  out.append([len(b),int(b[-1,1]) if len(b) else 0,int(((np.linalg.norm(np.diff(p[:,1:4],axis=0),axis=1)>.1)&(np.diff(p[:,0])<.04)).sum()),n,None if f is None else (f*1000).round().astype(int).tolist()])
 print(d.name,len(fc),*out,flush=True)
 np.savez(root/'r2'/(d.name+'.npz'),**kw)
