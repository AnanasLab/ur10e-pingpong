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
  sim.reset({'ball':dict(name='ball',kind='sphere',size=.02,mass=.0027,friction=mu,pose=T,velocity=np.r_[v,omega],fixed=False)},last(fk(q,pre)))
  return PhysicsSchemaTools.sdfPathToInt(sim.dyn['ball'][0].GetPath())
 with open(root/'fit_spin.csv','w',buffering=1) as log:
  w=csv.writer(log);w.writerow('run mu keep wx wy wz n t2 d2 e100 e300 e600'.split())
  for mu,keep in [(.22,6),(.04,6),(.08,6),(.015,6)]:
   for tag in ['6126','6200','6313','6352']:
    a=np.load(root/(tag+'.npz'));off,B,pre=a['off'],a['B'],int(a['pre'])
    joints=CubicSpline(a['bt'],a['joints'])
    mount=np.load(root/('mount'+tag+'.npz'))
    if keep not in (4,5):off,B=mount['off'],mount['B']
    def inv(r):
     ti,at=r[:2]
     def frame(t):
      T=last(fk(joints(t),pre))['tool0']
      return T[:3,3]+T[:3,:3]@off,T[:3,:3]@B
     x,R=frame(at);n=R[:,2]
     p=(r[2:5]+r[8:11])/2+(at-ti)*(r[5:8]+r[11:14])/2
     loc=R.T@(p-x);loc[2]=0
     def pt(t):
      y,R=frame(t);return y+R@loc
     u=(pt(at+.004)-pt(at-.004))/.008
     vi=r[5:8]+[0,0,-9.81*(at-ti)]
     vo=r[11:14]+[0,0,-9.81*(at-ti)]
     return np.cross(n,vi-u+2.5*(vo-vi))/.02,np.cross(n,vo-u)/.02
    omega=inv(a['records'][0])[0] if keep in (2,4) else np.zeros(3)
    r=a['records'][0]
    ti,at=r[:2];h=at-ti-.055;u=r[5:8];g=np.array([0.,0.,-9.81])
    x=r[2:5]+u*h+.5*g*h*h;v=u+g*h
    # Estimate only from the first incoming and outgoing segments (<=180 ms).
    before=np.load(root/f'spin-{tag}-0.22-2.npy')
    mask=(before[:,0]>at+.06)&(before[:,0]<at+.16)
    h0=before[mask,0]-at
    goal=r[8:10]+(before[mask,0]-ti)[:,None]*r[11:13]
    change=np.mean((goal-before[mask,1:3])*h0[:,None],0)/np.mean(h0**2)
    omega=inv(r)[0]+np.cross([0,0,1.],np.r_[change,0.])/.008
    idx=init(x,v,joints(at-.055))
    times=np.arange(1,round((a["time"][-1]-at)*hz)+1)/hz-.055
    frames=fk(joints(at+times),pre);series=[];prev=-1;events=[]
    for step in sim._steps(len(times),frames):
     sim.api.update_transformations(False,True,True,False)
     st=sim._objects()['ball'];x=st['pose'][:3,3];v=st['velocity'][:3]
     tm=at+times[step];series.append([tm,*x,*v])
     if prev<0<v[2] and x[2]>.1:events.append([tm,*x])
     prev=v[2]
     if x[2]<.04:break
     sim.sim.apply_force_at_pos(sim.id.ToLongInt(),idx,carb.Float3(*(-.0027*.12*np.linalg.norm(v)*v).tolist()),carb.Float3(*x.tolist()),'Force')
    arr=np.array(series)
    np.save(root/f'spin-{tag}-{mu}-{keep}.npy',arr)
    def err(tm):
     if tm>arr[-1,0] or tm>a['time'][-1]:return None
     tgt=a['ball'][np.argmin(abs(a['time']-tm))]
     return np.linalg.norm(arr[np.argmin(abs(arr[:,0]-tm)),1:3]-tgt[:2])*1000
    t2=a['records'][1,1]
    w.writerow([tag,mu,keep,*omega,len(events),round(1000*(events[1][0]-t2),1) if len(events)>1 else None,err(t2),*[err(at+k) for k in [.1,.3,.6]]])
   print('FREE',mu,keep,flush=True)
 sim.close()
 print('DONE',flush=True)
except Exception:
 traceback.print_exc()
finally:app.close()
