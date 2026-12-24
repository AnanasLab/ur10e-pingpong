from frames_align import *
from relative_plate import correct_normal
from pure_align import estimate
for tag in ['6126','6164','6200','6233','6313','6352']:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 q=np.load(d/'rally.npz')['neutral']
 CAMS[0]['T']=cameras(last(fk(q,pre)))['wrist']
 videos=[]
 for name,w,o in zip(['wrist','left','right'],[240,320,320],[92,64,266]):
  cap=cv2.VideoCapture(str(d/(name+'.mp4')))
  videos.append([cap.read()[1][:w,o:o+w,::-1] for _ in range(82)])
  cap.release()
 old=[];new=[]
 for i in [24,36,48,60,72]:
  frames=[np.median(v[i:i+7],axis=0).astype('uint8') for v in videos]
  estimates=[estimate(ims,np.array([.1,-.98,.21208]),np.eye(3)) for ims in zip(*(v[i:i+7] for v in videos))]
  R=Rotation.from_rotvec(np.median([Rotation.from_matrix(e[1]).as_rotvec() for e in estimates if e],axis=0)).as_matrix()
  old.append(R[:,2]);new.append(correct_normal(frames,R)[:,2])
 def summary(xs):
  y=np.array(xs)[:,:2]*57.3
  return np.round([*np.median(y,axis=0),np.max(np.linalg.norm(y-np.median(y,axis=0),axis=1))],3)
 print(tag,summary(old),summary(new),flush=True)

