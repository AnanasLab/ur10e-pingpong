from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,disable_viewport_updates=True,limit_cpu_threads=6))
from pxr import Usd,UsdGeom
import numpy as np
from pathlib import Path
from pxr import Gf
dst=Path('twin_v2/compare_spin');dst.mkdir(exist_ok=True)
for f in Path("twin_v2").glob("*.usdc"):
 s=Usd.Stage.Open(str(f));a=np.load(f.with_suffix(".npz"))
 tool=s.GetPrimAtPath('/World/Robot/tool0');ball=s.GetPrimAtPath('/World/Props/ball')
 assert tool and ball and s.GetPrimAtPath('/World/Robot/tool0/plate')
 k=len(a['ball'])//2
 x=np.asarray(UsdGeom.Xformable(ball).GetLocalTransformation(Usd.TimeCode(float(k)))).T[:3,3]
 print(f,len(tool.GetAttribute('xformOp:transform').GetTimeSamples()),len(ball.GetAttribute('xformOp:translate').GetTimeSamples()),np.linalg.norm(x-a['ball'][k]))
 assert np.allclose(x,a['ball'][k])
 b=np.load(f.with_name('mount'+f.stem+'.npz'))
 A=np.eye(4);A[:3,:3]=b['B']@a['B'].T;A[:3,3]=b['off']-A[:3,:3]@a['off']
 for child in tool.GetChildren():
  print(child.GetName(),flush=True)
  if child.GetName() in ('plate','backing','ribs','keel','handle'):
   attr=child.GetAttribute('xformOp:transform')
   old=np.asarray(attr.Get()).T
   attr.Set(Gf.Matrix4d(*(A@old).T.flatten().tolist()))
 sim=np.load(f.with_name('spin-'+f.stem+'-0.22-2.npy'))
 ghost=UsdGeom.Sphere.Define(s,'/World/Predicted')
 ghost.CreateRadiusAttr(.020);ghost.CreateDisplayColorAttr([Gf.Vec3f(1,.22,.025)])
 UsdGeom.Gprim(s.GetPrimAtPath('/World/Props/ball/g0')).CreateDisplayColorAttr([Gf.Vec3f(1,1,1)])
 UsdGeom.Gprim(s.GetPrimAtPath('/World/Robot/tool0/plate')).CreateDisplayColorAttr([Gf.Vec3f(.7,.74,.77)])
 op=ghost.AddTranslateOp();visibility=ghost.CreateVisibilityAttr()
 for n,tm in enumerate(a['time']):
  if tm<sim[0,0] or tm>sim[-1,0]:
   visibility.Set('invisible',n);continue
  visibility.Set('inherited',n)
  op.Set(Gf.Vec3d(*[float(np.interp(tm,sim[:,0],sim[:,j])) for j in [1,2,3]]),n)
 blue=UsdGeom.Sphere.Define(s,'/World/Baseline')
 blue.CreateRadiusAttr(.020);blue.CreateDisplayColorAttr([Gf.Vec3f(.05,.4,1)])
 op=blue.AddTranslateOp();visibility=blue.CreateVisibilityAttr()
 sim=np.load(f.with_name('spin-'+f.stem+'-0.22-5.npy'))
 for n,tm in enumerate(a['time']):
  if tm<sim[0,0] or tm>sim[-1,0]:
   visibility.Set('invisible',n);continue
  visibility.Set('inherited',n)
  op.Set(Gf.Vec3d(*[float(np.interp(tm,sim[:,0],sim[:,j])) for j in [1,2,3]]),n)
 s.Export(str(dst/f.name))
 check=Usd.Stage.Open(str(dst/f.name))
 assert len(check.GetPrimAtPath('/World/Predicted').GetAttribute('xformOp:translate').GetTimeSamples())>10
print('VALIDATED',flush=True)
app.close()
