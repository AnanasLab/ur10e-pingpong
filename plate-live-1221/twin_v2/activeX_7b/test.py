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
 weights={'final':dict(np.load(root.parent/'offline/current.npz')),'720':dict(np.load(folder/'snapshot.npz'))}
 def run(tag,which,drive):
  global off,B,pre,mu,omega
  rng=np.random.default_rng(index+1211)
  d=next(Path('logs').glob('real-179788'+tag+'*'))
  d=next(Path('logs').glob('real-179795'+str(case)+'*'))
  log=np.load(d/'rally.npz');q0=log['neutral'];pre=166.3894137332476
  m=np.load(d/'mount.npz');tool=last(fk(m['q'],pre))['tool0']
  info=dict(off=tool[:3,:3].T@(m['x']-tool[:3,3]),B=tool[:3,:3].T@m['R'])
  off=np.array(info['off']);B=np.array(info['B'])
  W=last(fk(q0,pre))['tool0']
  from scipy.optimize import least_squares
  def tilt(q0,degree):
   T=last(fk(q0,pre))['tool0'];center=T[:3,3]+T[:3,:3]@off
   target=Rotation.from_euler('y',degree,degrees=True).as_matrix()@T[:3,:3]
   def fun(q):
    f=last(fk(q,pre))['tool0']
    return np.r_[f[:3,3]+f[:3,:3]@off-center,.4*Rotation.from_matrix(f[:3,:3]@target.T).as_rotvec()]
   return least_squares(fun,q0).x
  serve=log['serve_q']
  corr=tilt(q0,deg)-q0
  observed={"2545":{"1":[-1.2692,-0.1004],"2":[-0.6471,0.1132],"3":[-1.5037,-0.1139]},"2621":{"1":[-1.2844,0.1145],"2":[-1.4328,0.3993],"3":[-1.0228,0.507],"4":[-1.3599,-0.5466],"5":[-1.1361,-0.9743],"6":[-0.8205,-0.8557],"7":[-0.63,-0.1008],"8":[-1.4131,-0.6049],"9":[-3.0393,-0.358]},"2795":{"1":[-1.1561,-0.0781],"2":[-1.579,-0.1821],"3":[-1.5616,-0.0738],"5":[-1.1205,-0.6491],"6":[0.2271,-0.8706],"7":[-0.5222,-0.666],"8":[-1.2174,-0.2773],"9":[-1.3518,-0.3949],"10":[-1.5117,0.1145],"11":[-0.8471,-0.5155],"12":[-1.8269,-1.1748],"13":[-0.8793,-1.3678],"14":[-0.7497,-0.6513],"15":[-1.0053,-0.9706],"16":[0.5446,-0.7161],"17":[-1.3984,-0.087]},"2905":{},"2942":{"1":[-1.0887,-0.0638],"2":[-1.0759,0.1149],"3":[-2.1626,-0.0372],"4":[-1.5325,0.4674],"5":[-1.0114,0.0055],"6":[-0.8668,-0.1006],"7":[-1.5211,0.2665],"8":[-0.8117,0.034],"9":[-3.2172,0.2073],"10":[-1.4017,-0.4146],"11":[-1.6616,-1.1362],"12":[-1.2892,-0.7475],"13":[-1.1969,-1.3048],"14":[-0.2587,-1.155],"15":[-1.1609,-1.2075],"16":[-1.5944,-1.0505],"17":[-2.1349,0.0052],"18":[-0.9692,-0.8663],"19":[-1.1165,-0.5236],"20":[-1.1863,-0.6213],"21":[0.2112,-0.1075],"22":[-2.194,-0.3523]},"3161":{"1":[-0.8142,-0.5765],"2":[-0.7682,-0.1978],"3":[-0.9087,-0.1834],"4":[0.2661,-0.0397],"5":[-0.2201,-0.009],"6":[0.4002,-0.1672],"7":[-0.4831,0.0794],"8":[0.085,0.2987],"9":[-3.2173,0.3625],"11":[-1.364,1.1314]},"3202":{"1":[-1.4261,-0.1954],"2":[-1.725,1.3521],"3":[-1.6961,0.9428],"5":[-1.159,0.1729],"6":[-0.4297,0.8451],"7":[-0.7205,-0.3523],"8":[-0.7856,0.1607],"9":[-0.6378,0.3483],"10":[-3.466,-0.3304]}}[str(case)]
  pool=np.array([[-1.2692,-0.1004],[-0.6471,0.1132],[-1.5037,-0.1139],[-1.2844,0.1145],[-1.4328,0.3993],[-1.0228,0.507],[-1.3599,-0.5466],[-1.1361,-0.9743],[-0.8205,-0.8557],[-0.63,-0.1008],[-1.4131,-0.6049],[-3.0393,-0.358],[-1.1561,-0.0781],[-1.579,-0.1821],[-1.5616,-0.0738],[-1.1205,-0.6491],[0.2271,-0.8706],[-0.5222,-0.666],[-1.2174,-0.2773],[-1.3518,-0.3949],[-1.5117,0.1145],[-0.8471,-0.5155],[-1.8269,-1.1748],[-0.8793,-1.3678],[-0.7497,-0.6513],[-1.0053,-0.9706],[0.5446,-0.7161],[-1.3984,-0.087],[-1.0887,-0.0638],[-1.0759,0.1149],[-2.1626,-0.0372],[-1.5325,0.4674],[-1.0114,0.0055],[-0.8668,-0.1006],[-1.5211,0.2665],[-0.8117,0.034],[-3.2172,0.2073],[-1.4017,-0.4146],[-1.6616,-1.1362],[-1.2892,-0.7475],[-1.1969,-1.3048],[-0.2587,-1.155],[-1.1609,-1.2075],[-1.5944,-1.0505],[-2.1349,0.0052],[-0.9692,-0.8663],[-1.1165,-0.5236],[-1.1863,-0.6213],[0.2112,-0.1075],[-2.194,-0.3523],[-0.8142,-0.5765],[-0.7682,-0.1978],[-0.9087,-0.1834],[0.2661,-0.0397],[-0.2201,-0.009],[0.4002,-0.1672],[-0.4831,0.0794],[0.085,0.2987],[-3.2173,0.3625],[-1.364,1.1314],[-1.4261,-0.1954],[-1.725,1.3521],[-1.6961,0.9428],[-1.159,0.1729],[-0.4297,0.8451],[-0.7205,-0.3523],[-0.7856,0.1607],[-0.6378,0.3483],[-3.466,-0.3304]])
  noise=np.random.default_rng(2212+index).choice(pool,65)
  for j,xy in observed.items():noise[int(j)-1]=xy
  mu=.22;omega=np.zeros(3)
  h=.16;x=origin+np.array([px/1000,py/1000,.02-h*vz-4.905*h*h])
  vel=np.array([0.,0.,vz+9.81*h])
  incoming0=np.r_[x,vel,omega];idx=init(x,vel,serve)
  packets=np.fromfile(d/'detections.bin').reshape(-1,19)
  ages=packets[:,0,None]-packets[:,1:4]+lags
  ages=ages[np.isfinite(ages).all(1)&(ages.min(1)>0)&(ages.max(1)<.15)]
  q=serve.copy();v=np.zeros(6);goal=q.copy();ref=q.copy();rv=v.copy()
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
  for k in range(2600):
   if k*60>=tick*125:
    tick+=1
    delays=ages[rng.integers(len(ages))]
    wait=max(delays)
    rays=[];mat=np.zeros((3,3));vec=np.zeros(3)
    for j,c in enumerate(cams):
     T=cameras(last(fk(q,pre)))['wrist'] if j==0 else np.array(c['T'])
     K=np.array(c['K']);pos=x+vel*(wait-delays[j])
     pt=T[:3,:3].T@(pos-T[:3,3])
     if pt[2]<=.025:continue
     xy=pt[:2]/pt[2];f=np.diag(K)[:2]
     uv=xy*f+K[:2,2]-[[92,0],[64,0],[266,0]][j]
     if np.minimum(uv,(240 if j==0 else 320)-uv).min()<.02*f[0]/pt[2]+1.5:continue
     u=T[:3,:3]@np.r_[xy+rng.normal(0,.35,2)/f,1.]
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
     prev=evaltiny(feat,weights[which])[0,:6];goal=q0+prev+corr;decisions+=1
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
     dv=np.r_[vx,vy,outz]-vel if len(shots)==1 else np.r_[noise[len(shots)-2],0.]*np.pi/180*(vel[2]-prior)
     sim.sim.apply_force_at_pos(sim.id.ToLongInt(),idx,carb.Float3(*(.0027*hz*dv).tolist()),carb.Float3(*x.tolist()),'Force')
     hits.append([t,*local,*vel,*dv,*x,*(T[:3,:3]@B)[:,2],prior])
    if prior>0>=vel[2] and len(shots)>1:heights.append(x[2]-level)
    prior=vel[2];t+=.0005
   record.append([t,*q,*ref,*x,*vel])
   if k%625==0:print('STATUS',ms,tag,k,len(heights),flush=True)
   if x[2]<origin[2]-.078 or len(heights)>=25:break
  n=0
  for hit,height in zip(hits[1:],heights):
   if height<.04:break
   n+=1
  T=last(fk(q,pre))['tool0']
  end=B.T@(T[:3,:3].T@(x-T[:3,3])-off)
  np.savez(str(out)+'.npz',rec=record,hits=hits,h=heights,n=n,obs=obs_count,decisions=decisions,incoming=incoming0,noise=noise,end=end)
  print('RESULT',name,n,decisions,np.round(np.array(heights)*100,1),flush=True)
 work=Path(__file__).parent
 cases=[[2545,4.4152,-23.378,-2.4024,2.1697,-0.033643679999999995,0.02305573028571429],[2621,-12.0256,-11.6129,-2.3842,2.1851,-0.0882490835760699,-0.04965843602957652],[2795,-8.5507,7.4575,-2.6331,2.3903,-0.058680751095347344,-0.023266768203630283],[2905,-45.9844,-48.2576,-2.0026,1.6788,-0.144185759130697,-0.07535838816782361],[2942,-13.8576,17.3741,-2.6422,2.4118,-0.017207301782421656,0.01964038106945301],[3161,-5.2734,-12.4865,-2.5381,2.3238,-0.028538416230366487,-0.07524391361256542],[3202,-14.6593,-16.453,-2.5873,2.3339,-0.1533469769409775,-0.04435823989845571]]
 ms=80
 bias=float(os.getenv('BIAS','1.16'))
 deg=[0.,.5,.8,1.2][int(os.environ['WORKER'])]
 for index,(case,px,py,vz,outz,vx,vy) in enumerate(cases):
  name=f'b{bias}_{case}_{deg}'
  if not (work/(name+'.npz')).exists():run('6352','final',(17.033,.693,.145))
 sim.close()
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()

