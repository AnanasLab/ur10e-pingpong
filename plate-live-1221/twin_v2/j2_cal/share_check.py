from vision49_j2.camera import Mixed
import cv2 as cv,numpy as np,time
from pathlib import Path
cv.setNumThreads(1)
net=Mixed()
d=Path("logs/real-1797968274011770972")
images=[]
for key,x,k in zip(['wrist','left','right'],[92,64,266],[240,320,320]):
 v=cv.VideoCapture(str(d/(key+'.mp4')))
 frames=[]
 for i in range(60):
  ok,img=v.read()
  frames.append(img[:k,x:x+k,::-1].copy())
 images.append(frames)
 v.release()
samples=[]
for i in range(630):
 start=time.monotonic()
 det=net.boxes([a[i%60] for a in images])
 dt=time.monotonic()-start
 if i>=30:samples.append(dt*1000)
 time.sleep(max(0,1/60-dt))
print('600 mixed ms',np.percentile(samples,[50,95,99,100]),'above frame',sum(np.array(samples)>1000/60))
