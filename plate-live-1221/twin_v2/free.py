from pathlib import Path
import sys,os,traceback,json,csv
root=Path(__file__).resolve().parent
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
  sim.reset({'ball':dict(name='ball',kind='sphere',size=.02,mass=.0027,friction=.22,pose=T,velocity=np.r_[v,0.,0.,0.],fixed=False)},last(fk(q,pre)))
  return PhysicsSchemaTools.sdfPathToInt(sim.dyn['ball'][0].GetPath())
 with open(root/f'free{hz}.csv','w',buffering=1) as log:
  w=csv.writer(log);w.writerow(['run','hit','timing_ms','vz_isaac','vz_real','error_xy_mm','error_z_mm'])
  for tag in ['6126','6200','6313','6352']:
   a=np.load(root/(tag+'.npz'));off,B,pre=a['off'],a['B'],int(a['pre'])
   joints=CubicSpline(a['bt'],a['joints'])
   for i,r in enumerate(a['records'][:1]):
    ti,at=r[:2];h=at-ti-.055;u=r[5:8];g=np.array([0.,0.,-9.81])
    x=r[2:5]+u*h+.5*g*h*h;v=u+g*h
    idx=init(x,v,joints(at-.055))
    times=np.arange(1,round((a["time"][-1]-at)*hz)+1)/hz-.055
    frames=fk(joints(at+times),pre);event=None;series=[];prev=-1;events=[]
    for step in sim._steps(len(times),frames):
     sim.api.update_transformations(False,True,True,False)
     st=sim._objects()['ball'];x=st['pose'][:3,3];v=st['velocity'][:3]
     tm=at+times[step];series.append([tm,*x,*v])
     if prev<0<v[2] and x[2]>.1:events.append([tm,*x])
     prev=v[2]
     sim.sim.apply_force_at_pos(sim.id.ToLongInt(),idx,carb.Float3(*(-.0027*.12*np.linalg.norm(v)*v).tolist()),carb.Float3(*x.tolist()),'Force')
    np.save(root/(tag+'-free.npy'),np.array(series))
    for ix,r0 in enumerate(a['records']):
     z=np.array(series)[np.argmin(abs(np.array(series)[:,0]-r0[1]))]
     target=a['ball'][np.argmin(abs(a['time']-r0[1]))]
     w.writerow([tag,ix+1,'',z[-1],'',np.linalg.norm(z[1:3]-target[:2])*1000,(z[3]-target[2])*1000])
    print('events',tag, np.round(events,3),flush=True)
   print('COMPLETED',tag,flush=True)
   if False:
    init(a['ball'][0],np.zeros(3),a['q'][0])
    stage=sim.stage;sim.sim.detach_stage()
    stage.SetTimeCodesPerSecond(500.);stage.SetStartTimeCode(0.);stage.SetEndTimeCode(float(len(a['q'])-1))
    ball=stage.GetPrimAtPath('/World/Props/ball');P.RigidBodyAPI(ball).CreateKinematicEnabledAttr(True)
    for k,poses in fk(a['q'],pre).items():
     op=stage.GetPrimAtPath('/World/Robot/'+k).GetAttribute('xformOp:transform')
     for n in range(0,len(poses),4):op.Set(xf(poses[n]),n)
    for n,pt in enumerate(a['ball']):ball.GetAttribute('xformOp:translate').Set(Gf.Vec3d(*pt.tolist()),n)
    stage.Export(str(root/(tag+'.usdc')));sim.cache.Erase(sim.id);sim.id=None
 sim.close()
 print('DONE',flush=True)
except Exception:
 traceback.print_exc()
finally:app.close()

