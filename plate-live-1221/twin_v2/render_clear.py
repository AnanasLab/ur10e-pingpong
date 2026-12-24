from pathlib import Path
import numpy as np,sys,json,traceback
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent.parent/'winter-20261216/scene'))
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,renderer="RealTimePathTracing",multi_gpu=False,disable_viewport_updates=True,limit_cpu_threads=6))
try:
 from sorbonne.model import fk,last,Config
 from sorbonne.rtx import RTX,xf
 from pxr import UsdGeom,UsdShade,Gf,Vt,Sdf
 from PIL import Image
 keys=('wrist','left','right')
 rig={}
 for i,(k,c) in enumerate(zip(keys,json.load(open(root.parent/'K60.json')))):
  h,w=(240,424) if not i else (480,640)
  K=np.array(c['K']);K[:2]*=2;K[:2,2]+=.5
  rig[k]=dict(K=K,size=(w*2,h*2),near=.024 if i==0 else .19)
 r=RTX(app,Config(engine='isaac',cameras=keys),{},quality='rtx',rig=rig)
 s=r.stage
 parent=UsdGeom.Xform.Define(s,'/World/Racket150');op=parent.AddTransformOp()
 for file in sorted((root/'views').glob('*.npz')):
  a=np.load(file);name=file.stem
  path='/World/Racket150/'+name
  mesh=UsdGeom.Mesh.Define(s,path)
  mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(a['v'],'f')))
  mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(a['f'].flatten().astype('i')))
  mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(a['f']),3,'i')))
  mesh.CreateSubdivisionSchemeAttr('none')
  metal=name=='aluminium';pla=name in ('A_head','B_nut')
  mat=UsdShade.Material.Define(s,path+'/Material')
  sh=UsdShade.Shader.Define(s,path+'/Material/Surface');sh.CreateIdAttr('UsdPreviewSurface')
  sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*((.85,.86,.88) if pla else (.76,.77,.78))))
  sh.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(0. if pla else .84)
  sh.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.36 if metal else .6)
  mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
 for tag in ['6126','6352']:
  a=np.load(root/(tag+'camera.npz'));links=last(fk(a['q'],int(a['pre'])))
  cams={k:np.array(c['T']) for k,c in zip(keys,json.load(open(root.parent/'K60.json')))}
  cams['wrist']=a['wrist']
  op.Set(xf(a['W']))
  r.move(links,cams,{})
  for _ in range(9):r.draw(1)
  for k,v in r.rgb.items():
   im=v.get_data(do_array_copy=True)[:,:,:3]
   print(tag,k,im.shape,im.mean(),flush=True)
   Image.fromarray(im).save(root/'views'/(tag+k+'.png'))
 print('DONE',flush=True)
except Exception:traceback.print_exc()
finally:app.close()

