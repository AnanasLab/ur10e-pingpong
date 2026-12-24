from test import *
import relative_plate as rp,inspect
from sorbonne.model import fk,last
# Check the corrected normal against an independent reconstruction method, excluding its own reference image.
for tag in ['6126','6200','6313','6352']:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 q=np.load(d/'rally.npz')['neutral']
 pre=int(np.load(root.parent/'6126.npz')['pre'])
 m=np.load(root.parent/('mount'+tag+'.npz'))
 n=(last(fk(q,pre))['tool0'][:3,:3]@m['B'])[:,2]
 videos=[]
 for name,off in [('left',64),('right',266)]:
  cap=cv2.VideoCapture(str(d/(name+'.mp4')))
  videos.append([cap.read()[1][:320,off:off+320,::-1] for _ in range(80)])
  cap.release()
 with np.load('rail_refs.npz') as refs:
  errs=[];inc=[]
  for k in (24,36,48,60,72):
   ims=[None]+[np.median(v[k:k+7],axis=0).astype('uint8') for v in videos]
   reg=[rp.register(ims,{str(j):refs[ref+str(j)] for j in (1,2)}) for ref in ('6126','6200','6313') if ref!=tag]
   nr=[x[1][:,2] for x in reg if x is not None]
   if len(nr)<2:continue
   b=np.median(nr,axis=0);b/=np.linalg.norm(b)
   inc.append(np.degrees(np.arccos(b[2])));errs.append(np.degrees(np.arccos(np.clip(n@b,-1,1))))
  print(tag,len(errs),'tilt',round(np.degrees(np.arccos(n[2])),3),'estimated',np.round(inc,3),'error',np.round(errs,3))
