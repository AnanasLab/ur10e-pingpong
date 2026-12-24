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

 work=Path(__file__).parent
 mu=.22;pre=166.3894137332476
 worker=int(os.getenv("WORKER","0"))
 variants=[('spin',True,0.),('zero',False,0.),('offset',True,-.8),('half',True,-.4)]
 tags=['5684','5558','5646','4279','4329','4690','4506','4572','4622','2545','2621','2795','2905','2942','3161','3202','4392']
 with open(work/f'edge{worker}.csv','w',buffering=1) as log:
  w=csv.writer(log);w.writerow('mode tag hit local_x local_y normal_x normal_y dxin dyin dzin dxreal dyreal dzreal dxsim dysim dzsim wx wy wz event_ms input_fit output_fit gap'.split())
  stored={(r['tag'],int(r['hit'])):np.array([float(r[k]) for k in ('wx','wy','wz')]) for r in csv.DictReader(open(work/'check2.csv'))}
  baseShapes=shapes.copy()
  for mode,keep,tilt,dx in [('in5',True,-1.19967283,-.005),('out5',True,-1.19967283,.005),('noLip',True,-1.19967283,0.)]:
   shapes={k:v for k,v in baseShapes.items() if not (mode=='noLip' and k.startswith('lip'))}
   for tag in tags:
    if int(tag)<4000:continue
    a=np.load(work/(tag+'.npz'));off,B=a['off'],a['B']
    Btrue=B.copy()
    T=last(fk(a['neutral'],pre))['tool0'][:3,:3]
    if tilt:B=T.T@Rotation.from_rotvec(np.deg2rad([.27860846,tilt,0])).as_matrix()@T@B
    joints=CubicSpline(a['bt'],a['joints']);omega=np.zeros(3)
    for i,at in enumerate(a['times'][:-1]):
     f=a['fl'][i];u=f[3:6];vtarget=a['fl'][i+1,6:9]
     W=last(fk(joints(at),pre))['tool0'];center=W[:3,3]+W[:3,:3]@off
     R=W[:3,:3]@Btrue;local=R.T@(f[:3]-center)
     if i and max(abs(local[0]),abs(local[1]))<.06:continue
     omega=stored.get((tag,i),np.zeros(3))
     # Keep XY from the incoming camera fit. Set expected contact height from telemetry.
     pos=f[:3]+(.020-local[2])*R[:,2]
     if max(abs(local[0]),abs(local[1]))>=.06:
      dim=int(np.argmax(abs(local[:2])))
      pos+=R[:,dim]*np.sign(local[dim])*dx
     h=-.022;g=np.array([0.,0.,-9.81]);drag=-.12*np.linalg.norm(u)*u
     x=pos+h*u+.5*h*h*(g+drag);v=u+h*(g+drag)
     idx=init(x,v,joints(at+h))
     times=np.arange(1,round(.045*hz)+1)/hz+h
     frames=fk(joints(at+times),pre);event=None
     for step in sim._steps(len(times),frames):
      sim.api.update_transformations(False,True,True,False)
      st=sim._objects()['ball'];x=st['pose'][:3,3];v=st['velocity'][:3]
      if event is None and v[2]>0:event=times[step]
      sim.sim.apply_force_at_pos(sim.id.ToLongInt(),idx,carb.Float3(*(-.0027*.12*np.linalg.norm(v)*v).tolist()),carb.Float3(*x.tolist()),'Force')
     launch=v-(g-.12*np.linalg.norm(v)*v)*times[-1]
     w.writerow([mode,tag,i,*local[:2],*R[:2,2],*u,*vtarget,*launch,*omega,None if event is None else event*1000,f[9],a['fl'][i+1,9],local[2]-.02])
     omega=st['velocity'][3:].copy() if keep and event is not None else np.zeros(3)
    print('CASE',mode,tag,flush=True)
 sim.close()
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()
