from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,disable_viewport_updates=True,limit_cpu_threads=6))
from pxr import Usd,UsdGeom
import numpy as np
from pathlib import Path
for f in Path("twin_v2").glob("*.usdc"):
 s=Usd.Stage.Open(str(f));a=np.load(f.with_suffix(".npz"))
 tool=s.GetPrimAtPath('/World/Robot/tool0');ball=s.GetPrimAtPath('/World/Props/ball')
 assert tool and ball and s.GetPrimAtPath('/World/Robot/tool0/plate')
 k=len(a['ball'])//2
 x=np.asarray(UsdGeom.Xformable(ball).GetLocalTransformation(Usd.TimeCode(float(k)))).T[:3,3]
 print(f,len(tool.GetAttribute('xformOp:transform').GetTimeSamples()),len(ball.GetAttribute('xformOp:translate').GetTimeSamples()),np.linalg.norm(x-a['ball'][k]))
 assert np.allclose(x,a['ball'][k])
print('VALIDATED',flush=True)
app.close()
