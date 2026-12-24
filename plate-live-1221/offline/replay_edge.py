from real import *
import align
q=np.load('offline/badq.npy')
T=tool(q);off,basis=attach(Q,FACE,np.eye(3));center=T[:3,3]+T[:3,:3]@off;R=T[:3,:3]@basis
CAMS[0]['T']=pose_camera(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))['wrist']
ims=[cv.imread('logs/real-1797883791500352797/grip%d.png'%j)[:,:,::-1] for j in range(3)]

import align as candidate, time
cv.setNumThreads(1)
src=Path('logs/real-1797883791500352797')
def frames(name,x,n):
 cap=cv.VideoCapture(str(src/(name+'.mp4')))
 cap.set(cv.CAP_PROP_POS_FRAMES,cap.get(cv.CAP_PROP_FRAME_COUNT)-110)
 out=[]
 for k in range(110):
  ok,img=cap.read()
  if ok and k%5==0:out.append(img[:n,x:x+n,::-1].copy())
 cap.release()
 return out
a=list(zip(*(frames(*s) for s in [('wrist',92,240),('left',64,320),('right',266,320)])))
import pre_edge
for module in (pre_edge,candidate):
 start=time.monotonic()
 good=[e for imgs in a if (e:=module.estimate(imgs,center,R)) is not None]
 print(module.__name__,len(good),len(a),time.monotonic()-start)
 if good:print(np.percentile([[*(x-center)*1000,align.tilt(Y),r] for x,Y,v,r in good],[0,50,100],axis=0))
from unittest.mock import patch
import tempfile,real
from engine import Rally
from types import SimpleNamespace
from backends.stand.jog.motion import feedback
from backends.stand.servo import register
from contextlib import closing
for k in range(0,21,7):
 stream=iter(a[k:k+7])
 with tempfile.TemporaryDirectory(dir='offline') as f,patch.object(real,'estimate',candidate.estimate),patch.object(real,'sample',lambda _:(np.full(3,time.monotonic()),next(stream))):
  src=SimpleNamespace(maps=None,reset=lambda:None,read=lambda _:[],epoch=time.monotonic())
  n,m=locate(src,q,Path(f))
  with closing(Rally(src,n,m)) as run:
   x=feedback(q,register(.0391));run.reset(x)
   for i in range(500):
    run.t=i*.008
    run.drive(x,run.controller.v[:6],(),deadline=None,publish=lambda *a,**kw:True)
    x=run.controller.x.copy()
    if run.ready:break
   print(run.ready,run.reason,run.t)
   assert run.ready and not run.reason
