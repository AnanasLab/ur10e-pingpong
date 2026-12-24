from plate import *
import real,time,cv2,json,sys
from types import SimpleNamespace
from projection import CAMS
root=Path(__file__).resolve().parent
cv2.setNumThreads(1)
def render(q,gap,W):
 np.savez(root/'ask.npz',q=q,pre=ctrl.pre(ctrl.target(Q,gap)[6]),W=W)
 (root/'ask.npz').replace(root/'req.npz')
 start=time.time()
 while not (root/'rgb.npz').exists():
  if time.time()-start>60:raise TimeoutError()
  time.sleep(.025)
 frames=[[] for _ in range(7)]
 with np.load(root/'rgb.npz') as data:
  for j,(key,o,w) in enumerate(zip(['wrist','left','right'],[92,64,266],[240,320,320])):
   c=CAMS[j];K=np.array(c['K'])
   grid=np.mgrid[0:w,o:w+o][::-1].transpose(1,2,0).copy().astype('f')
   uv=cv2.undistortPoints(grid.reshape(-1,1,2),K,np.array(c['D']),P=K).reshape(w,w,2)*2+.5
   for seq,im in zip(frames,data[key]):seq.append(cv2.remap(im,uv,None,cv2.INTER_LINEAR))
 (root/'rgb.npz').unlink()
 return frames
def locate(frames,q,d,aligned):
 d.mkdir(exist_ok=True,parents=True)
 for j,img in enumerate(frames[0]):cv2.imwrite(str(d/f'{j}.png'),img[:,:,::-1])
 seq=iter(frames)
 def sample(_):
  ims=next(seq,None)
  if ims is None:return None
  return np.full(3,time.monotonic()),ims
 real.sample=sample
 return real.locate(SimpleNamespace(maps=None,alignment_only=True),q,d,aligned=aligned)[0]
def test(name,R,pivot,gap,shift=np.zeros(3)):
 c=FACE+pivot-R@pivot+shift
 H=np.eye(4);H[:3,:3]=R;H[:3,3]=c
 M=np.linalg.inv(real.tool(Q))@H
 q=Q.copy();res=dict(name=name,gap=gap*1000)
 for j in range(3):
  W=real.tool(q)@M
  res[str(j)]=[real.tilt(W[:3,:3]),*list((W[:3,3]-FACE-SHIFT*(j>0))*1000)]
  print(name,j,res[str(j)],flush=True)
  if j==2:break
  d=root/name/str(j)
  frames=render(q,gap,W)
  try:q=locate(frames,q,d,j==1)
  except RuntimeError as err:
   res['error']=str(err);print(err);break
 return res
if __name__=='__main__':print(test('zero',np.eye(3),np.array([0,.0414,-.02508]),WIDTH))
