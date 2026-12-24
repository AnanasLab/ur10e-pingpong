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
    P.MaterialAPI(surface.GetPrim()).CreateRestitutionAttr(.88)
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
 weights={'final':dict(np.load(root/'select_v8/v8.npz'))}
 def run(tag,which,drive):
  global off,B,pre,mu,omega
  rng=np.random.default_rng(int(tag)+index)
  d=next(Path('logs').glob('real-179788'+tag+'*'))
  q0=np.array(info['q']);pre=info['pre']
  off=np.array(info['off']);B=np.array(info['B'])
  W=last(fk(q0,pre))['tool0']
  assert np.allclose(1000*(W[:3,3]+W[:3,:3]@off-origin),info['delta'])
  a=np.load(root/(tag+'.npz'))
  omega=np.array(json.load(open(root/'spin_profile.json'))['initial_omega_world_rad_s'][tag])
  mu=.22
  z=a['records'][0];h=z[1]-z[0]-.21
  x=z[2:5]+h*z[5:8]-[0,0,4.905*h*h];vel=z[5:8]-[0,0,9.81*h]
  rp=np.random.default_rng(122249+index)
  x=origin+np.array([0,0,.32])+rp.uniform(-1,1,3)*[.015,.015,.03]
  vel=rp.uniform(-1,1,3)*[.04,.04,.05]
  omega=rp.uniform(-2,2,3)
  vision=[];base_boxes=[]
  net.sendall(np.full(19,-2.).tobytes())
  incoming0=np.r_[x,vel,omega];idx=init(x,vel,q0)
  packets=np.fromfile(d/'detections.bin').reshape(-1,19)
  ages=packets[:,0,None]-packets[:,1:4]+lags
  ages=ages[np.isfinite(ages).all(1)&(ages.min(1)>0)&(ages.max(1)<.15)]
  q=q0.copy();v=np.zeros(6);goal=q.copy();ref=q.copy();rv=v.copy()
  b0=1/(1+np.tan(np.pi/125))
  b1=-2*b0*np.cos(2*np.pi*6.15/125)
  z1=np.zeros(6);z2=z1.copy()
  hist=[q.copy() for _ in range(4)]
  T0=last(fk(q0,pre))['tool0']
  def point(q):
   T=last(fk(q,pre))['tool0']
   R=T[:3,:3]@T0[:3,:3].T
   return T[:3,3]+R@(origin-T0[:3,3])-origin,R@np.diag([-1.,-1.,1.])
  def pv(q,v):return (point(q+v*.0005)[0]-point(q-v*.0005)[0])/.001
  w,damp,lag=drive
  out=work/name
  hits=[]
  record=[];history=np.zeros((36,36),'f');prev=np.zeros(6)
  fil=Ballistic(delta,origin);lastpos=None;pending=[];shots=[];decisions=0;down=False
  prior=vel[2];t=0.;tick=0;obs_count=0;peak=-1.;heights=[]
  for k in range(12500):
   if k*60>=tick*125:
    tick+=1
    delays=ages[rng.integers(len(ages))]
    wait=max(delays)
    links=last(fk(q,pre));W=links['tool0'].copy()
    W[:3,3]+=W[:3,:3]@off;W[:3,:3]=W[:3,:3]@B
    rgb.sendall(np.r_[q,pre,W.flatten(),x].astype('d').tobytes())
    if tick==1:
     read(rf,3*352*352*3,'B')
     old=(t,q.copy(),x.copy(),links,wait)
     rgb.sendall(np.r_[q,pre,W.flatten(),x].astype('d').tobytes())
    (at,arm,xyz,snap,lat),old=old,(t,q.copy(),x.copy(),links,wait)
    ts=at-delta
    net.sendall(np.r_[ts,cameras(snap)['wrist'].flatten()].astype('d').tobytes()+read(rf,3*352*352*3,'B').tobytes())
    a=read(nf,43)
    rays=[(ts[j],j,row[:3],row[3:]) for j,row in enumerate(a[15:33].reshape(3,6)) if np.isfinite(row).all()]
    hit=None if np.isnan(a[33]) else (a[33],a[34:37],bool(a[37]))
    obs_count+=int(hit is not None)
    base_boxes.append(a[38:43]);vision.append(np.r_[at,xyz,lat,a[:15],a[33:38],arm])
    if index==0 and tick%30==0:print('FRAME',tick,len(rays),decisions,flush=True)
    pending.append((at+lat,rays,hit))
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
   ref=ref+.008*rv
   u=ref-q0; y=b0*u+z1
   z1=b1*(u-y)+z2;z2=b0*u-(2*b0-1)*y
   hist.append(q0+y)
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
   if x[2]<origin[2]-.078 or len(heights)>=10:break
  n=0
  for hit,height in zip(hits[1:],heights):
   if max(abs(hit[1]),abs(hit[2]))>.075:break
   n+=1
  np.savez(out.with_suffix('.npz'),rec=record,hits=hits,h=heights,n=n,obs=obs_count,decisions=decisions,incoming=incoming0,vision=vision,base_boxes=base_boxes)
  print('RESULT',name,n,decisions,np.round(np.array(heights)*100,1),flush=True)
 work=root/'select_v8'
 sys.path.insert(0,str(work))
 from pipe49 import sock,read
 rgb=sock('rgb');rf=rgb.makefile('rb')
 net=sock('det');nf=net.makefile('rb')
 cases=json.load(open(root/'grip49/poses.json'))
 ms=90
 for index,(name,info) in sorted(enumerate(cases.items()),key=lambda z:z[1][0] not in ("s_D_-5","s_Y_-5"))[:10]:
  if not (work/(name+'.npz')).exists():
   run('6352','final',(17.033-.223*10/45,.693+.389*10/45,.145-.382*10/45))
 sim.close()
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()
