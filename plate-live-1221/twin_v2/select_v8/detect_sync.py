import json
SYNC_OFFSET=.070-json.load(open("plate_lag_v2.json"))["relative_lag_s"][0]
import sys
sys.path.append('twin_v2/select_v8')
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
from choose import select
import torch
@torch.inference_mode()
def infer(src):
 a=torch.from_numpy(np.stack([cv.resize(x,(384,384)) for x in src])).cuda().permute(0,3,1,2).half()/255
 p=net.model(a)[0]
 _,idx=p[:,4].topk(64,dim=-1)
 idx[:,0]=p[:,4].argmax(-1)
 b=p[:,:5].transpose(1,2).gather(1,idx[:,:,None].expand(-1,-1,5)).float().cpu().numpy()
 b[:,:,:4]*=np.array([len(x)/384 for x in src])[:,None,None]
 return b


def detect(f,c):
 case=-1
 while True:
  case+=1
  tracker=Tracker()
  i=0
  while True:
   a=read(f,19)
   if a[0]<-1:break
   ts=a[:3];CAMS[0]['T']=a[3:].reshape(4,4)
   imgs=[cv.remap(im,m,None,cv.INTER_LINEAR) for im,m in zip(read(f,3*352*352*3,'B').reshape(3,352,352,3),maps)]
   pred=infer(imgs)
   raw=pred[:,0,:].astype(float)
   det=raw.copy()
   selected=select(pred[1],det[2],ts[1]-ts[2])
   if selected[4]>0:
    det[1]=selected
    det[1,4]=max(.25,selected[4])
   else:det[1,4]=0
   if i<400:
    cv.imwrite('twin_v2/select_v8/cache/%d_%04d.png'%(case,i),imgs[1][:,:,::-1])
   if det[1,4]>=.25 and np.linalg.norm(det[1,:2]-[262,126])<6:det[1,4]=0
   hit=tracker.push(np.full(3,ts[0]+SYNC_OFFSET),det[:,4]<=0,det)
   res=np.full((3,6),np.nan)
   for j,b in enumerate(det):
    uv=view(j,b)
    if uv is not None:res[j]=np.concatenate(ray(j,uv))
    if b[4]>=.25:cv.circle(imgs[j],tuple(b[:2].astype(int)),int(b[2]/2),(0,255,0),1)
   if i in (0,7,12,16,23,30,45,60,90):
    cv.imwrite('twin_v2/select_v8/view%d.jpg'%i,np.hstack([cv.copyMakeBorder(imgs[0],0,80,0,80,0),*imgs[1:]])[:,:,::-1])
   i+=1
   c.sendall(np.r_[det.flatten(),res.flatten(),np.full(5,np.nan) if hit is None else np.r_[hit[0],hit[1],hit[2]],raw[1]].astype('d').tobytes())
serve('det',detect)
