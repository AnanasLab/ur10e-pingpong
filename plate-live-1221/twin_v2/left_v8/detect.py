import sys
sys.path.append('twin_v2/left_v8')
from pipe49 import *
from vision import Reader,WINDOWS
from fusion import Tracker,view,ray,CAMS
import cv2 as cv
net=Reader('/det/vision.pt','cuda')
maps=[]
for j,(o,y,w) in enumerate(WINDOWS):
 K=np.array(CAMS[j]['K'])
 grid=np.mgrid[0:w,o:w+o][::-1].transpose(1,2,0).copy().astype('f')
 uv=cv.undistortPoints(grid.reshape(-1,1,2),K,np.array(CAMS[j]['D']),P=K).reshape(w,w,2)-[o-16,-16]
 maps.append(uv.astype('f'))
def detect(f,c):
 while True:
  tracker=Tracker()
  i=0
  while True:
   a=read(f,19)
   if a[0]<-1:break
   ts=a[:3];CAMS[0]['T']=a[3:].reshape(4,4)
   imgs=[cv.remap(im,m,None,cv.INTER_LINEAR) for im,m in zip(read(f,3*352*352*3,'B').reshape(3,352,352,3),maps)]
   patches=[imgs[1][y:y+160,100:260] for y in (0,116)]
   raw=net.batch(imgs+patches)[0][:,0,:].astype(float)
   det=raw[:3].copy()
   for b,y0 in zip(raw[3:],(0,116)):
    if b[4]<.25 or not 7<b[2]<34 or not 7<b[3]<34:continue
    if min(b[0],b[1],160-b[0],160-b[1])<max(b[2],b[3])/2+1:continue
    if det[1,4]<.25:det[1]=b+[100,y0,0,0,0]

   if det[1,4]>=.25 and np.linalg.norm(det[1,:2]-[262,126])<6:det[1,4]=0
   hit=tracker.push(ts,det[:,4]<=0,det)
   res=np.full((3,6),np.nan)
   for j,b in enumerate(det):
    uv=view(j,b)
    if uv is not None:res[j]=np.concatenate(ray(j,uv))
    if b[4]>=.25:cv.circle(imgs[j],tuple(b[:2].astype(int)),int(b[2]/2),(0,255,0),1)
   if i in (0,7,12,16,23,30,45,60,90):
    cv.imwrite('twin_v2/left_v8/view%d.jpg'%i,np.hstack([cv.copyMakeBorder(imgs[0],0,80,0,80,0),*imgs[1:]])[:,:,::-1])
   i+=1
   c.sendall(np.r_[det.flatten(),res.flatten(),np.full(5,np.nan) if hit is None else np.r_[hit[0],hit[1],hit[2]],raw[1]].astype('d').tobytes())
serve('det',detect)
