import numpy as np,cv2 as cv,csv
from pathlib import Path
cv.setNumThreads(1)
names=sorted(i['session'] for i in csv.DictReader(open('twin_v2/real_yolo/split.csv')) if i['group']=='test')
names=names[:1]+["real-1798117898889058171","real-1798118093625869651"]
for k in ('left','right'):
 def image(n):
  cap=cv.VideoCapture('logs/'+n+'/'+k+'.mp4');ok,f=cap.read();cap.release()
  return cv.cvtColor(f,cv.COLOR_BGR2GRAY)
 a=image(names[0])
 pts=cv.goodFeaturesToTrack(a,1000,.005,8)
 out=[]
 for n in names:
  b=image(n)
  q,ok,err=cv.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(21,21))
  m=(ok.ravel()>0)&(err.ravel()<12)
  T,inl=cv.estimateAffinePartial2D(pts[m],q[m],method=cv.RANSAC,ransacReprojThreshold=.8)
  xy=np.array([[64,32,1],[320,240,1],[560,400,1]])
  delta=xy@T.T-xy[:,:2]
  out.append([np.linalg.norm(delta[1]),np.linalg.norm(delta,axis=1).max(),inl.sum(),m.sum()])
 print(k,'first to last',delta.round(3),'max',np.max(out,0),'min inliers',np.min(out,0)[2])
