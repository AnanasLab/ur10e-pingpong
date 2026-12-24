from truth import *
import sys
sys.path.insert(0,'vision49_live')
from x7 import Ballistic
from fusion import Tracker as RawTracker
from choose import select
from plate import Q,WIDTH,ctrl,FACE,SHIFT
import json
from collections import deque
from types import SimpleNamespace
import multiprocessing as mp
src=Path('vision49_live/engine.py').read_text()
exec(src[src.index('def oversized'):src.index('class Rally:')])
exec('class Offline:\n'+src[src.index('    def vision('):src.index('    def decide(')])
CAL=json.load(open("vision49_live/plate_lag_v2.json"))
BASE_LAG=np.array([.070,.0673,.0805])
jaw=ctrl.target(Q,WIDTH)[6]
origin=FACE+SHIFT
class Input:
 def read(self,t):
  while self.i<len(self.b) and self.b[self.i,0]<=t:
   i=self.i;self.i+=1
   yield self.b[i,0],self.b[i,1:4],self.boxes[i]
class Track(SideDetections):
 def __init__(self):
  super().__init__();self.accepted=[]
 def clean(self,t,det):
  row=super().clean(t,det)
  self.accepted.append(row[1])
  return row
def forecast(boxes,b,st,ep):
 r=Offline();r.source=Input();r.source.i=0;r.source.b=b;r.source.boxes=boxes
 r.player=SimpleNamespace(plan=None)
 r.history=deque(maxlen=80);r.epoch=ep;r.first=None;r.points=[]
 r.filter=Ballistic(BASE_LAG-np.array(CAL["relative_lag_s"]),origin)
 r.side=Track();r.track=Tracker()
 t0=b[0,0]-ep
 next_t=np.floor((t0-.15)*60)/60
 out=[]
 for u in st:
  t=u[0]
  if t<t0-.22:continue
  if t>b[-1,0]-ep+.05:break
  x=np.r_[u[3:9],jaw]
  r.history.append((t,x))
  if t<next_t-.000001:continue
  next_t=max(next_t+1/60,t+.001)
  r.vision(x,t)
  if r.player.plan is None:out.append([t]+[np.nan]*6)
  else:
   pos,v,stamp,cross,dest,inc=r.player.plan
   out.append([t,stamp,cross,*(dest+origin[:2]),*v[:2]])
 ac=np.zeros((len(b),5));ac[:len(r.side.accepted)]=r.side.accepted
 return np.array(out),ac
def run(name):
 b,t,ep,st=read(name)
 ref=np.load(w/('ref-'+name+'.npy'))
 raw=b[:,4:].reshape(-1,3,5)
 path=w/('boxes-'+name+'.npy')
 pp=np.load(path,mmap_mode='r') if mode=='lag' else np.load(left/('cand-'+name+'.npz'))['pred'][:,None]
 errors=[];allac=[]
 for k in range(pp.shape[1]):
  for sel in (False,True):
   boxes=raw.copy()
   boxes[:,1]=pp[:,k,0]
   if sel:
    for i,p in enumerate(pp[:,k]):
     q=select(p,raw[i,2],b[i,2]-b[i,3]-.0673+.0805)
     if q[4]>0:q[4]=max(.25,q[4])
     boxes[i,1]=q
   arr=b.copy();arr[:,0]+=.00223*k; a,ac=forecast(boxes,arr,st,ep);allac.append(ac)
   np.save(w/(mode+'-plans-'+name+'-'+str(2*k+int(sel))+'.npy'),a)
   e=[]
   for row in ref:
    at=row[0];xy=row[1:3]
    i=np.searchsorted(a[:,0],at-.150,side='right')-1
    tm,stamp,cross,x,y,vx,vy=a[max(0,i)]
    if i<0 or not np.isfinite(stamp) or tm-stamp>.35 or cross-tm<=.07:
     e.append([np.nan]*5);continue
    diff=([x,y]-xy)*1000
    e.append([*diff,np.linalg.norm(diff),(cross-at)*1000,np.linalg.norm(diff+np.array([vx,vy])*(at-cross)*1000)])
   errors.append(np.array(e).reshape(-1,5))
 np.savez(w/(mode+'-eval-'+name+'.npz'),e=np.stack(errors,1),ac=np.stack(allac,1))
 print(name,len(b),len(ref),flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 with mp.Pool(5) as pool:pool.map(run,sessions)
 print('DONE')

