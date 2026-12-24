import sys
sys.path.insert(0,'vision49_j2')
from pathlib import Path
import numpy as np
from engine import *
import adapt,correct,x7
from projection import project
from types import SimpleNamespace
class Diagnostic(adapt.Ballistic):
 def push(self,*args):
  result=super().push(*args)
  if result is not None:
   self.results=np.stack([m[4] for m in (self.plan,self.calibrated,self.output,result)])
  return result
class Source:
 def read(self,t):
  while self.i<len(self.v):
   r=self.v[self.i]
   if r[0]+r[4]+.00223>t:break
   self.i+=1;yield r[0]+r[4]+.00223,r[0]+np.array(CAL['lag_seconds']),r[5:20].reshape(3,5).copy()
def run(path):
 data=np.load(path);v=data['vision'];s=data['rec'];hit=data['hits'][1:]
 r=Rally.__new__(Rally)
 r.source=Source();r.source.i=0;r.source.v=v
 r.filter=Diagnostic(BASE_LAG-np.array(CAL['relative_lag_s']),FACE+SHIFT)
 r.player=SimpleNamespace(plan=None);r.history=deque(maxlen=80);r.epoch=0;r.first=None;r.points=[]
 r.side=SideDetections();r.track=Tracker();next_t=0;out=[]
 for k,row in enumerate(s[:1500]):
  t=k*.008;x=np.r_[s[max(0,k-1),1:7],ctrl.target(Q,WIDTH)[6]]
  r.history.append((t,x))
  if t<next_t-.000001:continue
  next_t=max(next_t+1/60,t+.001)
  r.vision(x,t)
  if r.player.plan is not None:out.append((t,r.filter.results.copy()))
 errors=[]
 for h in hit:
  if h[0]>t:break
  prior=[b for a,b in out if 0.15<=h[0]-a<.18]
  if prior:errors.append(1000*(prior[-1]+r.filter.origin[:2]-[np.interp(h[0],s[:,0],s[:,j]) for j in [13,14]]))
 return errors
if __name__=='__main__':
 E=[]
 for p in Path(__file__).parent.glob('s_*.npz'):
  if 'actor' in p.name:continue
  e=run(p);E+=e
  print(p.name,len(e),np.round(np.median(e,axis=0)[:,0],1) if e else '-')
 print('median xy',np.median(E,axis=0),'radius',np.median(np.linalg.norm(E,axis=-1),axis=0))
