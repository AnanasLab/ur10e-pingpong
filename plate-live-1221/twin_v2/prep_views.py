from frames_align import *
import importlib.util
import os,json
folder=Path('../policy125/runs/plate150-B1fZC4Ct').resolve()
spec=importlib.util.spec_from_file_location('cad',folder/'plate.py')
cad=importlib.util.module_from_spec(spec);spec.loader.exec_module(cad)
old=os.getcwd();os.chdir(folder);parts=cad.parts();os.chdir(old)
dst=root/'views';dst.mkdir(exist_ok=True)
for name,mesh,*rest in parts:np.savez(dst/(name+'.npz'),v=mesh.vertices,f=mesh.faces)
for tag in ['6126','6352']:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 q=np.load(d/'rally.npz')['neutral']
 links=last(fk(q,pre));m=np.load(root/('mount'+tag+'.npz'))
 T=np.eye(4);T[:3,:3]=m['B'];T[:3,3]=m['off']
 W=links['tool0']@T
 print(tag,W)
 np.savez(root/(tag+'camera.npz'),q=q,pre=pre,W=W,wrist=cameras(links)['wrist'])

