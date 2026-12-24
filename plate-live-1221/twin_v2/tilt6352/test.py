from pathlib import Path
import sys,os,traceback,json,csv
root=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(root.parent.parent/'winter-20261216/scene'))
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,disable_viewport_updates=True,enable_crashreporter=False,limit_cpu_threads=6))
try:
 from sorbonne.physx import Physics,P,X,UsdGeom,Gf,xf,PhysicsSchemaTools
 from sorbonne.model import fk,last,Config
 import carb,numpy as np
 from scipy.spatial.transform import Rotation
 from scipy.interpolate import CubicSpline
 class Pong(Physics):
  def geom(self,path,g,surface=None):
   if path.endswith('/ball/g0'):
    P.MaterialAPI(surface.GetPrim()).CreateRestitutionAttr(e)
    X.PhysxMaterialAPI(surface.GetPrim()).CreateRestitutionCombineModeAttr('max')
    for k,(size,pos) in shapes.items():
     super().geom('/World/Robot/tool0/'+k,dict(type='box',size=size,p=off+B@pos,q=Rotation.from_matrix(B).as_quat()),surface)
   super().geom(path,g,surface)
   if path.endswith('/ball/g0'):
    mass=P.MassAPI(self.stage.GetPrimAtPath('/World/Props/ball'))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(2/3*.0027*.02**2))
 shapes=json.load(open(root/'shapes.json'))
 shapes['plate']=[[.150,.150,.002],[0,0,-.001]]
 shapes['backing']=[[.150,.150,.006],[0,0,-.005]]
 hz=int(os.environ.get('HZ','2000'))
 sim=Pong(Config(engine='isaac',physics_hz=hz,hz=125,cameras=()))
 def init(x,v,q):
  T=np.eye(4);T[:3,3]=x
  sim.reset({'ball':dict(name='ball',kind='sphere',size=.02,mass=.0027,friction=mu,pose=T,velocity=np.r_[v,omega],fixed=False)},last(fk(q,pre)))
  return PhysicsSchemaTools.sdfPathToInt(sim.dyn['ball'][0].GetPath())
 sys.path.insert(0,str(root.parent))
 from tiny import evaltiny
 from plate_ballistic import Ballistic
 import stroke as st
 from sorbonne.model import cameras
 origin=np.array([.1,-.98,.21208]);cams=json.load(open('K60.json'))
 cfg=json.load(open('plate_lag_v2.json'))
 lags=np.array(cfg['lag_seconds'])
 base=np.array([.070,.0673,.0805])
 delta=base-np.array(cfg['relative_lag_s'])
 shapes['plate']=[[.15,.15,.002],[0,0,-.001]]
 shapes['backing']=[[.1596,.1571,.00308],[0,0,-.00354]]
 del shapes['ribs']
 for side in (-1,1):
  shapes['lip'+str(side+1)]=[[.0086,.1571,.0028],[side*.0755,0,.00126]]
  shapes['edge'+str(side+1)]=[[.0048,.1571,.00988],[side*.0774,0,-.00494]]
 folder=root.parent.parent/'policy125/runs/plate150-B1fZC4Ct/plate150-streak-7404270/grip1222'
 weights={'final':dict(np.load(folder/'final.npz')),'720':dict(np.load(folder/'snapshot.npz'))}
 def run(tag,which,drive):
  global off,B,pre,mu,omega
  rng=np.random.default_rng(99818+i)
  d=next(Path('logs').glob('real-179788'+tag+'*'))
  q0=np.load(d/'rally.npz')['neutral']
  pre=int(np.load(root/'6126.npz')['pre'])
  a=np.load(root/(tag+'.npz'));m=np.load(root/('mount'+tag+'.npz'))
  off,B=m['off'],m['B']
  rot=last(fk(q0,pre))['tool0'][:3,:3]
  n=rot@B[:,2]; axis=np.cross(n,[0,0,1.]); axis/=np.linalg.norm(axis)
  original=np.arccos(n[2])
  if deg>=0:
   B=rot.T@Rotation.from_rotvec(axis*(original-np.deg2rad(deg))).as_matrix()@rot@B
  actual=np.degrees(np.arccos(np.clip((rot@B)[2,2],-1,1)))
  assert abs(actual-(deg if deg>=0 else np.degrees(original)))<.00001
  print('START',i,deg,actual,flush=True)
  omega=np.array(json.load(open(root/'spin_profile.json'))['initial_omega_world_rad_s'][tag])
  mu=.22
  z=a['records'][0];h=z[1]-z[0]-.21
  x=z[2:5]+h*z[5:8]-[0,0,4.905*h*h];vel=z[5:8]-[0,0,9.81*h]
  rp=np.random.default_rng(40801+i)
  x+=rp.uniform(-1,1,3)*[.015,.015,.03]
  vel+=rp.uniform(-1,1,3)*[.04,.04,.05]
  omega+=rp.uniform(-2,2,3)
  mu=rp.uniform(.154,.286)
  initstate=np.r_[x,vel,omega,mu,e]
  with np.load(root/'pairs100'/f'{i:03}-80.npz') as prevfile:
   assert str(prevfile['tag'])==tag and np.array_equal(prevfile['par'],initstate)
   if deg<0:control=prevfile['rec']
  idx=init(x,vel,q0)
  packets=np.fromfile(d/'detections.bin').reshape(-1,19)
  ages=packets[:,0,None]-packets[:,1:4]+lags
  ages=ages[np.isfinite(ages).all(1)&(ages.min(1)>0)&(ages.max(1)<.15)]
  q=q0.copy();v=np.zeros(6);goal=q.copy();ref=q.copy();rv=v.copy()
  hist=[q.copy() for _ in range(4)]
  T0=last(fk(q0,pre))['tool0']
  def point(q):
   T=last(fk(q,pre))['tool0']
   R=T[:3,:3]@T0[:3,:3].T
   return T[:3,3]+R@(origin-T0[:3,3])-origin,R@np.diag([-1.,-1.,1.])
  def pv(q,v):return (point(q+v*.0005)[0]-point(q-v*.0005)[0])/.001
  w,damp,lag=drive
  out=folder2/f"{i:03}_{int(deg*100):03}"
  hits=[]
  record=[];history=np.zeros((36,36),'f');prev=np.zeros(6)
  fil=Ballistic(delta,origin);lastpos=None;pending=[];shots=[];decisions=0;down=False
  prior=vel[2];t=0.;tick=0;obs_count=0;peak=-1.;heights=[]
  for k in range(12500):
   if k*60>=tick*125:
    tick+=1
    delays=ages[rng.integers(len(ages))]
    wait=max(delays)
    noise=rng.normal(0,.35,(3,2))
    rays=[];mat=np.zeros((3,3));vec=np.zeros(3)
    for j,c in enumerate(cams):
     T=cameras(last(fk(q,pre)))['wrist'] if j==0 else np.array(c['T'])
     K=np.array(c['K']);pos=x+vel*(wait-delays[j])
     pt=T[:3,:3].T@(pos-T[:3,3])
     if pt[2]<=.025:continue
     xy=pt[:2]/pt[2];f=np.diag(K)[:2]
     uv=xy*f+K[:2,2]-[[92,0],[64,0],[266,0]][j]
     if np.minimum(uv,(240 if j==0 else 320)-uv).min()<.02*f[0]/pt[2]+1.5:continue
     u=T[:3,:3]@np.r_[xy+noise[j]/f,1.]
     u/=np.linalg.norm(u);o=T[:3,3]
     ts=t+wait-delays[j]-delta[j]
     rays.append((ts,j,o,u))
     M=np.eye(3)-np.outer(u,u);mat+=M;vec+=M@o
    hit=None
    if len(rays)>=2:
     loc=np.linalg.solve(mat,vec);stamp=np.mean([r[0] for r in rays])
     if lastpos is not None and loc[2]<lastpos[2]-.008:down=True
     lastpos=loc;hit=(stamp,loc,down);obs_count+=1
    pending.append((t+wait,rays,hit))
    while pending and pending[0][0]<=t:
     _,rr,hit=pending.pop(0);fil.push(rr,hit)
    if fil.plan is not None:
     pos,vb,stamp,cross,dest,incoming=fil.plan
     age=t-stamp;eta=cross-t;track=np.zeros((1,11))
     if eta>.07 and age<.35 and np.linalg.norm(vb[:2])<.65:
      dt=age+.07
      track=np.r_[pos+vb*dt+[0,0,.02-4.905*dt*dt],vb-[0,0,9.81*dt],dest,eta,age,1.][None]
     p,R=point(q);pr,_=point(ref)
     frame=st.observation(p[None],R[None],pv(q,v)[None],pr[None],pv(ref,rv)[None],track,np.array([[cross,np.clip(incoming,1.2,3.45)]]),np.array([[t]]),prev[None])
     history[1:]=history[:-1].copy();history[0]=frame[0]
     feat=np.r_[history[list(st.LAGS)].flatten(),(q-q0)*10,v*3,(ref-q)*20,frame[0,27:29],np.clip(np.r_[dest/.065,vb[:2]/.25,(incoming-2.4)/.6,age/.25],-3,3)]
     prev=evaltiny(feat,weights[which])[0,:6];goal=q0+prev;decisions+=1
   diff=goal-ref;mx=max(abs(diff).max(),1e-14)
   dv=diff*min(.75,(3.464101615*mx)**(2/3),125*mx)/mx-rv
   rv=rv+dv/max(1,np.max(abs(dv)/[.048,.048,.048,.072,.072,.048]))
   tcp=lambda r:last(fk(r,pre))['tcp'][:3,3]
   speed=np.linalg.norm(tcp(ref+rv*.001)-tcp(ref))*1000
   rv*=min(1,.30/max(speed,1e-8))
   ref=ref+.008*rv;hist.append(ref.copy())
   positions=[q.copy()]
   for j in range(4):
    age=1+lag-.25*j
    target=hist[-1-int(age)]*(1-age%1)+hist[-2-int(age)]*(age%1)
    v+=.002*(w*w*(target-q)-2*damp*w*v);q=q+.002*v;positions.append(q.copy())
   pp=np.array(positions);qs=(pp[:-1,None]+(pp[1:]-pp[:-1])[:,None]*np.arange(1,5)[None,:,None]/4).reshape(-1,6)
   for ix,step in enumerate(sim._steps(16,fk(qs,pre))):
    sim.api.update_transformations(False,True,True,False)
    state=sim._objects()['ball'];x=state['pose'][:3,3];vel=state['velocity'][:3]
    sim.sim.apply_force_at_pos(sim.id.ToLongInt(),idx,carb.Float3(*(-.0027*.12*np.linalg.norm(vel)*vel).tolist()),carb.Float3(*x.tolist()),'Force')
    if prior<0<vel[2] and x[2]>.1 and (not shots or t-shots[-1]>.17):
     shots.append(t);level=x[2]
     T=last(fk(qs[ix],pre))['tool0']
     local=B.T@(T[:3,:3].T@(x-T[:3,3])-off)
     hits.append([t,*local,*vel])
    if prior>0>=vel[2] and len(shots)>1:heights.append(x[2]-level)
    prior=vel[2];t+=.0005
   record.append([t,*q,*ref,*x,*vel])
   if k%625==0:print('STATUS',ms,tag,k,len(heights),flush=True)
   if x[2]<origin[2]-.078 or len(heights)>=100:break
  with out.with_suffix('.tmp').open('wb') as f:
   np.savez(f,deg=actual,case=i,tag=tag,par=initstate,rec=np.array(record),hits=hits,h=heights)
  out.with_suffix('.tmp').replace(out.with_suffix('.npz'))
  if deg<0:print('CONTROL',i,np.array_equal(np.array(record),control),flush=True)
  print('RESULT',i,deg,len(heights),round(t,2),flush=True)
 import fcntl
 ms=80;tag='6352';folder2=root/'tilt6352'
 ids=[3,6,9,12,19,22,25,28,35,38,41,44,51,54,57,60,67]
 tasks=[(-1,12),(-1,3)]+[(deg,i) for deg in [0,4,2,1,3,.5,2.5,1.5,3.5,.25] for i in ids]
 for deg,i in tasks:
  dest=folder2/f'{i:03}_{int(deg*100):03}'
  with dest.with_suffix('.lock').open('w') as guard:
   try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if dest.with_suffix('.npz').exists():continue
   e=np.random.default_rng(86201+i).uniform(.83,.90)
   a=(ms-35)/45
   run(tag,'final',(17.256-.223*a,.304+.389*a,.527-.382*a))
 sim.close()
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()
