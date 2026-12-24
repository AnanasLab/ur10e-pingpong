from fusion import *
from sorbonne.model import fk,cameras
from plate_ballistic import Ballistic
import csv
w=Path("twin_v2/rgb_v8")
poses=json.load(open(w.parent/'grip49/poses.json'))
delta=np.array([.070,.0673,.0805])-json.load(open("plate_lag_v2.json"))["relative_lag_s"]
origin=np.array([.1,-.98,.21208])
errors=[];forecasts=[]
for f in sorted(w.glob('s_*.npz')):
 if f.stem in ('s_Y_-5','s_D_-5'):continue
 a=np.load(f);v=a['vision'];pose=poses[f.stem]
 assert np.array_equal(a['incoming'],np.load(w.parent/'rgb_v8'/f.name)['incoming'])
 links=fk(v[:,-6:],pose['pre'])
 trackers=[Tracker() for _ in range(7)]
 filters=[Ballistic(delta,origin) for _ in trackers]
 predictions=[[] for _ in trackers]
 for i,row in enumerate(v):
  at=row[0];ts=at-delta
  CAMS[0]['T']=cameras({k:t[i] for k,t in links.items()})['wrist']
  left=row[10:15].copy()
  if np.linalg.norm(left[:2]-[262,126])<6:left[4]=0
  uv=project(row[1:4],1)[0]-[64,0]
  T=np.array(CAMS[1]['T']);z=(row[1:4]-T[:3,3])@T[:3,2]
  diam=.04*CAMS[1]['K'][0][0]/z
  perfect=np.r_[uv+.5,diam,diam,1]
  err=[]
  for k,bb in enumerate([left,row[10:15],perfect,np.zeros(5),row[10:15]+[.5,1.3,0,0,0],left+[.5,.5,0,0,0],row[10:15]]):
   det=row[5:20].reshape(3,5).copy();det[1]=bb
   if k==6:det[1,:2]+=[.5,1.3]
   rays=[]
   for j,b in enumerate(det):
    u=view(j,b)
    if u is not None:rays.append((ts[j],j,*ray(j,u)))
   h=trackers[k].push(ts if k not in (0,6) else np.full(3,at),det[:,4]<=0,det)
   if k==1:
    assert (h is None)==np.isnan(row[21])
    if h is not None:assert np.linalg.norm(h[1]-row[21:24])<1e-5
   err.append(np.linalg.norm(h[1]-row[1:4])*1000 if h is not None else np.nan)
   plan=filters[k].push(rays,h)
   if plan is None:continue
   pos,vb,stamp,cross,dest,inc=plan
   predictions[k].append([at+row[4],stamp,cross,*dest,*vb[:2]])
  if i:errors.append(err)
 rec=a['rec']
 for j,hit in enumerate(a['hits'][1:],1):
  t=hit[0]
  xy=np.array([np.interp(t,rec[:,0],rec[:,q]) for q in (13,14)])-origin[:2]
  e=[]
  for pred in predictions:
   p=[p for p in pred if p[0]<=t-.15]
   if len(p)==0 or t-p[-1][1]>.45 or p[-1][2]<t-.1:e.append(np.nan);continue
   _,_,cross,x,y,vx,vy=p[-1]
   e.append(1000*np.linalg.norm(xy-[x+vx*(t-cross),y+vy*(t-cross)]))
  forecasts.append(e)
print("runs",len(list(w.glob('s_*.npz'))))
for label,rows in [('3D',errors),('xy150',forecasts)]:
 x=np.array(rows);common=np.isfinite(x[:,:2]).all(1)
 print(label,len(x),sum(common))
 for j in range(7):
  print(j,np.isfinite(x[:,j]).sum(),np.nanpercentile(x[:,j],[50,95,99]).round(2),sum(x[:,j]>100),np.nanpercentile(x[common,j],[50,95]).round(2))
np.savez(w.parent/'select_v8/old47.npz',xyz=errors,xy=forecasts)

