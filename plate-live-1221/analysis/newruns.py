import cv2,numpy as np,json
from pathlib import Path
from plate import attach,ctrl,Q,WIDTH,FACE,SHIFT
from scipy.signal import find_peaks
jaw=ctrl.target(Q,WIDTH)[6];O=FACE+SHIFT
def pose(q):
 T=ctrl.poses(np.r_[q,jaw])['tool0']
 return T[:3,3]+T[:3,:3]@off,T[:3,:3]@B
def read(d):
 global tag,s,p,a,m,b,off,B,epoch,fc,t
 tag=d.name[11:15];a=np.load(d/'rally.npz');s=a['steps'];p=a['points'];fc=a['forecasts'];m=np.load(d/'mount.npz');b=a['feedback']
 off,B=attach(**dict(m));epoch=float((d/'epoch.txt').read_text())
 t=s[:,0]-(s[np.where(s[:,1]>0)[0][0],0]-fc[0,0] if len(fc) else 1.36)
def vid(d,name,times,sz):
 stamps=np.loadtxt(d/(name+'.csv'),skiprows=1,delimiter=',')[:,2]-epoch-[.070,.0673,.0805][['wrist','left','right'].index(name)]
 cap=cv2.VideoCapture(str(d/(name+'.mp4')));out=[];k=-1
 for ti in times:
  j=np.argmin(abs(stamps-ti))
  while k<j:cap.grab();k+=1
  ok,im=cap.retrieve()
  if not ok:im=np.zeros((240,424,3),np.uint8)
  if sz:im=cv2.resize(im,sz)
  cv2.putText(im,tag+' %.2f'%stamps[k],(3,14),0,.41,(0,255,255),1,cv2.LINE_AA)
  out.append(im)
 cap.release();return out
ds=[d for d in sorted(Path('logs').glob('real-*')) if '6126'<=d.name[11:15]<='6352']
for d in [ds[0],ds[-1]]:
 read(d)
 ii=find_peaks(-p[:,3],prominence=.065,distance=7)[0]
 for i,j in zip(ii, list(ii[1:])+[len(p)]):
  tm=p[i,0];x,R=pose(s[np.argmin(abs(t-tm)),3:9])
  print(tag,round(tm,3),round((p[i:j,3].max()-x[2]-.02)*100),np.round((p[i,1:3]-x[:2])*1000),round((p[i:j,3].max()-p[i,3])*100))
 print('feedback last',b[-1,-1],b[-1,-2]);print('end slide',p[-4:].round(3))
