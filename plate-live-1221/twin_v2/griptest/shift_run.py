from test import *
import relative_plate as rp,inspect
from scipy.optimize import least_squares
from sorbonne.model import fk,last
pivot=np.array([0,.051395,-.02508])
def references():
 refs={}
 for tag in ['6126','6200','6313']:
  d=next(Path('logs').glob('real-179788'+tag+'*'))
  q=np.load(d/'rally.npz')['neutral']
  m=np.load(root.parent/('mount'+tag+'.npz'))
  T=np.eye(4);T[:3,:3]=m['B'];T[:3,3]=m['off']
  f=render(q,WIDTH,real.tool(q)@T)
  for j in (1,2):refs[tag+str(j)]=np.median([seq[j] for seq in f],axis=0).astype(np.uint8)
 np.savez(root/'rail_refs.npz',**refs)
if not (root/'rail_refs.npz').exists():references()
realnormal=rp.correct_normal
ns=dict(vars(rp),__file__=str(root/'relative_plate.py'))
exec(inspect.getsource(realnormal),ns)
def measure(ang,axis):
 name=f's_{axis}_{ang:+}'
 R=Rotation.from_rotvec(np.deg2rad(ang)*np.array(dict(X=[1,0,0],Y=[0,1,0],D=[.70710678,.70710678,0],E=[.70710678,-.70710678,0])[axis])).as_matrix()
 n=R[:,0]
 gap=2*(.02+.0325*abs(n[1])+.0135*abs(n[2]))/n[0]-.0004
 H=np.eye(4);H[:3,:3]=R;H[:3,3]=FACE+[0,-.010,0]+pivot-R@pivot
 M=np.linalg.inv(real.tool(Q))@H
 q=Q.copy()
 res=dict(name=name,gap=gap*1000,axis=axis,angle=ang)
 def state(q,k):
  W=real.tool(q)@M
  res[k]=float(real.tilt(W[:3,:3]))
  res[k+'xyz']=list((W[:3,3]-FACE-SHIFT*(k!='initial'))*1000)
  return W
 for j,label in enumerate(['initial','coarse']):
  W=state(q,label)
  d=root/name/str(j)
  frames=render(q,gap,W)
  d.mkdir(exist_ok=True,parents=True)
  np.savez_compressed(d/'frames.npz',**{str(i):np.stack([f[i] for f in frames]) for i in range(3)})
  if j==0:
   try:q=locate(frames,q,d,False)
   except RuntimeError as err:res['error']=str(err);return res
  else:
   for key,fn in [('photo',realnormal),('sim',ns['correct_normal'])]:
    rp.correct_normal=fn
    try:state(locate(frames,q,d/key,True),key)
    except RuntimeError as err:res[key+'error']=str(err)
   state(real.solve(Q,(M[:3,3],M[:3,:3])),'exact')
 return res
for ang in [0,-6,6,-3,3,1,-1,2,-2,4,-4,5,-5]:
 for axis in (['X'] if ang==0 else ['X','Y','D','E']):
  res=measure(ang,axis)
  print('RESULT',res,flush=True)
  with open(root/'shift.jsonl','a') as f:f.write(json.dumps(res)+'\n')
