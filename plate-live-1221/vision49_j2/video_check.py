from vision49_j2.camera import Mixed
import cv2 as cv,numpy as np,time
from pathlib import Path
cv.setNumThreads(1)
net=Mixed()
name="real-1797968274011770972"
d=Path("logs")/name
b=np.load("twin_v2/left_v8/cand-"+name+".npz")["b"][:220].copy()
images=[]
for j,(key,x,k) in enumerate(zip(['wrist','left','right'],[92,64,266],[240,320,320])):
 t=np.loadtxt(d/(key+'.csv'),skiprows=1,delimiter=',')[:,2]
 ids=np.searchsorted(t,b[:,1+j]-.0001).clip(0,len(t)-1)
 print(key,max(abs(t[ids]-b[:,1+j])))
 v=cv.VideoCapture(str(d/(key+'.mp4')))
 v.set(1,int(ids.min()))
 frames={}
 for i in range(ids.min(),ids.max()+1):
  ok,img=v.read()
  if not ok:raise RuntimeError(key)
  frames[i]=img[:k,x:x+k,::-1].copy()
 images.append([frames[i] for i in ids])
 v.release()
times=[]
for i,imgs in enumerate(zip(*images)):
 t=time.perf_counter()
 b[i,4:]=net.boxes(imgs).ravel()
 times.append(1000*(time.perf_counter()-t))
print('ms',np.percentile(times[12:],[50,95]),'detections',np.sum(b[:,8::5]>.3,axis=0))
np.save('vision49_j2/check_boxes.npy',b)
