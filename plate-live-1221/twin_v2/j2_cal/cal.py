from pipe49 import *
from sorbonne.model import fk,last,cameras
from projection import project,CAMS
from fusion import OFF
import json
w=Path(__file__).parent
info=json.load(open(w.parent/'grip49/poses.json'))
rgb=sock('rgb');rf=rgb.makefile('rb')
net=sock('det');nf=net.makefile('rb')
rows=[]
for name in ['s_X_+3','s_D_-3','s_Y_+2']:
 assert not (w.parent/'j2_until'/(name+'.npz')).exists()
 cfg=info[name];pre=cfg['pre'];off=np.array(cfg['off']);B=np.array(cfg['B'])
 v=np.load(w.parent/'vision49'/(name+'.npz'))['vision'][1:175]
 for i,row in enumerate(v):
  q=row[-6:];x=row[1:4]
  link=last(fk(q,pre));W=link['tool0'].copy()
  W[:3,3]+=W[:3,:3]@off;W[:3,:3]=W[:3,:3]@B
  rgb.sendall(np.r_[q,pre,W.flatten(),x].astype('d').tobytes())
  img=read(rf,3*352*352*3,'B')
  if not i:continue
  net.sendall(img.tobytes())
  boxes=read(nf,15).reshape(3,5)
  CAMS[0]['T']=cameras(last(fk(v[i-1,-6:],pre)))['wrist']
  for j,b in enumerate(boxes):
   uv=project(v[i-1,1:4][None],j)[0]-OFF[j]+.5
   rows.append([j,*b,*uv])
 np.save(w/'cal.npy',rows)
 print(name,len(rows))
