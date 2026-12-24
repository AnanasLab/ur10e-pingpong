import sys
sys.path.append('twin_v2/vision49')
from pipe49 import *
from fusion import Tracker,view,ray,CAMS
import cv2 as cv
from projection import project
def detect(f,c):
 while True:
  tracker=Tracker()
  i=0
  while True:
   a=read(f,19)
   if a[0]<-1:break
   ts=a[:3];CAMS[0]['T']=a[3:].reshape(4,4)
   xyz=read(f,3)
   det=np.zeros((3,5))
   for j,offset in enumerate([92,64,266]):
    T=np.array(CAMS[j]['T']);z=(xyz-T[:3,3])@T[:3,2]
    if z<.025:continue
    uv=project(xyz,j)[0]-[offset,0]
    if np.min(np.minimum(uv,(240 if not j else 320)-uv))<0:continue
    radius=.02*np.array(CAMS[j]['K'])[0,0]/z
    det[j]=[*uv+.5,2*radius,2*radius,1]
   if det[1,4]>=.25 and np.linalg.norm(det[1,:2]-[262,126])<6:det[1,4]=0
   hit=tracker.push(ts,det[:,4]<=0,det)
   res=np.full((3,6),np.nan)
   for j,b in enumerate(det):
    uv=view(j,b)
    if uv is not None:res[j]=np.concatenate(ray(j,uv))
   c.sendall(np.r_[det.flatten(),res.flatten(),np.full(5,np.nan) if hit is None else np.r_[hit[0],hit[1],hit[2]]].astype('d').tobytes())
serve('ideal',detect)
