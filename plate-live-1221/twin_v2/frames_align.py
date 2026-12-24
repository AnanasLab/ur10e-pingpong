from pathlib import Path
from sorbonne.model import fk,last,cameras
from projection import CAMS,project
from scipy.spatial.transform import Rotation
import cv2,numpy as np
root=Path('twin_v2')
pre=int(np.load(root/'6126.npz')['pre'])
def tool(q):return last(fk(q,pre))['tool0']
def frames():
 for d in sorted(Path('logs').glob('real-1797886*')):
  if not (d/'mount.npz').exists():continue
  tag=d.name[11:15]
  q0=np.load(d/'mount.npz')['q']
  q=np.load(d/'rally.npz')['neutral']
  A=tool(q0)@np.linalg.inv(tool(q))
  for k in range(2):
   links=last(fk(q if k else q0,pre));CAMS[0]['T']=cameras(links)['wrist']
   x=np.array([.1,-.98,.21208]);B=np.eye(3)
   if k==0:
    ims=[cv2.imread(str(d/f'grip{j}.png'))[:,:,::-1] for j in range(3)]
    x=A[:3,:3]@x+A[:3,3];B=A[:3,:3]
   else:
    ims=[]
    for name,w,o in zip(['wrist','left','right'],[240,320,320],[92,64,266]):
     cap=cv2.VideoCapture(str(d/(name+'.mp4')))
     im=[]
     for i in range(23):
      ok,img=cap.read()
      if i>=9:im.append(img[:w,o:o+w,::-1])
     ims.append(np.median(im,axis=0).astype('uint8'));cap.release()
   yield tag,k,ims,x,B,links['tool0']
if __name__=='__main__':
 for tag,k,ims,x,B,T in frames():
  if tag!='6352':continue
  print(k,x)
  for j,o in enumerate([92,64,266]):
   print((project(x+np.array([[-.079,-.075,.003],[.079,-.075,.003],[.079,.075,.003],[-.079,.075,.003]])@B.T,j)-[o,0]).round(1))

