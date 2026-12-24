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
 import itertools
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
  actor.sendall(np.array([index],dtype='d').tobytes())
  q0=read(af,6).copy()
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
  for k in itertools.count():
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
    net.sendall(read(rf,3*352*352*3,'B').tobytes())
    det=read(nf,15)
    if tick>1:
     stamp=at+lags
     actor.sendall(np.r_[-2.,np.zeros(12),at+lat+.00223,stamp,det].tobytes())
     vision.append(np.r_[at,xyz,lat,det,arm])
   actor.sendall(np.r_[k*.008,q,v].tobytes())
   u=read(af,9)
   ref=u[:6];decisions=int(u[6])
   if u[8]:
    print('STOP',name,t,decisions,flush=True)
    break
   hist.append(ref.copy())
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
   if k%125==0:print('STATUS',name,k,len(hits),decisions,flush=True)
   if x[2]<origin[2]-.078:
    actor.sendall(np.full(13,-1.).tobytes())
    print('FALL',name,t,flush=True)
    break
  n=0
  for hit,height in zip(hits[1:],heights):
   if max(abs(hit[1]),abs(hit[2]))>.075:break
   n+=1
  np.savez(out.with_suffix('.npz'),rec=record,hits=hits,h=heights,n=n,obs=obs_count,decisions=decisions,incoming=incoming0,vision=vision,base_boxes=base_boxes)
  print('RESULT',name,n,decisions,len(hits),t,flush=True)
 work=root/'j2_until'
 sys.path.insert(0,str(work))
 from pipe49 import sock,read
 actor=sock('actor');af=actor.makefile('rb')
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
