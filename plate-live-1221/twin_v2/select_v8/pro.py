import sys
sys.path.insert(0,'vision49_live')
from x7 import Ballistic
from fusion import *
from fusion import Tracker as RawTracker
from choose import select
from sorbonne.model import fk,cameras
from projection import project
from collections import deque
FACE=np.array([.1,-1.03,.15708]);SHIFT=np.array([0,.05,.055])
source=Path("vision49_live/engine.py").read_text()
exec(source[source.index('def oversized'):source.index('class Rally:')])
root=Path('twin_v2/left_v8')
base=np.array([.070,.0673,.0805])
delta=base-json.load(open('plate_lag_v2.json'))["relative_lag_s"]
def run(f):
 d=Path("logs")/f.stem[5:]
 a=np.load(d/'rally.npz');ep=float((d/'epoch.txt').read_text())
 st=a['steps'];b=np.load(f);raw=b['b'];p=b['pred']
 st[:,0]-=st[np.where(st[:,1]>0)[0][0],0]-a['forecasts'][0,0]
 t=raw[:,1:4]-ep-base+.056
 idx=np.searchsorted(st[:,0],t[:,0]+delta[0],side='right')-1
 links=fk(st[idx.clip(0,len(st)-1),3:9],180)
 boxes=raw[:,4:].reshape(-1,3,5)
 alt=boxes.copy();alt[:,1]=p[:,0]
 new=boxes.copy()
 for i,row in enumerate(p):
  q=select(row,boxes[i,2],t[i,1]-t[i,2])
  if q[4]>0:q[4]=max(.25,q[4])
  new[i,1]=q
 shifted=new.copy();shifted[:,1,:2]+=[.5,1.3]
 results=[]
 for run in (alt,new,shifted):
  side=SideDetections();track=Tracker();fil=Ballistic(delta,FACE+SHIFT)
  preds=np.full((len(t),2),np.nan)
  for i,ts in enumerate(t):
   det=side.clean(ts,run[i])
   CAMS[0]['T']=cameras({k:m[i] for k,m in links.items()})['wrist']
   hit=track.push(ts,det[:,4]<=0,det)
   rays=[]
   for j,box in enumerate(det):
    uv=view(j,box)
    if uv is not None:rays.append((ts[j],j,*ray(j,uv)))
   plan=fil.push(rays,hit)
   if plan is None:continue
   pos,vel,stamp,cross,dest,inc=plan
   if cross-stamp<.11 or ts[2]+delta[2]-stamp>.035:continue
   for j in (0,2):
    k=np.searchsorted(t[:,j]+delta[j],stamp+.095)
    if k>=len(t) or k<=i:continue
    dt=t[k,j]+delta[j]-stamp
    if dt>.118 or dt>cross-stamp-.012:continue
    box=boxes[k,j]
    if box[4]<.65 or view(j,box) is None:continue
    if j==0:CAMS[0]['T']=cameras({name:m[k] for name,m in links.items()})['wrist']
    pt=FACE+SHIFT+[0,0,.020]+pos+vel*dt-[0,0,4.905*dt*dt]
    pt[:2]=FACE[:2]+SHIFT[:2]+dest+vel[:2]*(stamp+dt-cross)
    preds[i,j//2]=np.linalg.norm(project(pt,j)[0]-view(j,box))
  results.append(preds)
 return np.stack(results,1)
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(4) as pool:out=pool.map(run,sorted(root.glob('cand-real-*.npz')))
 a=np.vstack(out);np.save('twin_v2/select_v8/pro.npy',a)
 for j in range(2):
  x=a[:,:,j];common=np.isfinite(x).all(1)
  print(j,len(out),len(x),common.sum(),np.isfinite(x).sum(0),np.percentile(x[common],[50,90,95],axis=0).round(3),np.sum(x[common]>20,axis=0))

