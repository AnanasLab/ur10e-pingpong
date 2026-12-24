from pathlib import Path
import numpy as np, cv2 as cv
cv.setNumThreads(1)
root=Path('twin_v2')
for tag in ['6126','6200','6313','6352']:
 d=next(Path('logs').glob('real-179788'+tag+'*'))
 ts=np.loadtxt(d/'wrist.csv',skiprows=1,delimiter=',')[:,2]-float((d/'epoch.txt').read_text())-.014
 a=np.load(root/(tag+'.npz'))
 hits=a['records'][:,1]
 cap=cv.VideoCapture(str(d/'wrist.mp4')); ref=np.load(root/('im'+tag+'.npz'))['0']
 ref=cv.cvtColor(ref,cv.COLOR_RGB2GRAY)
 mask=np.zeros_like(ref)
 mask[152:203,18:90]=255;mask[152:203,151:235]=255
 mask[184:199,90:151]=255
 pts=cv.goodFeaturesToTrack(ref,100,.006,5,mask=mask)
 data=[]
 for i,tm in enumerate(ts):
  ok,img=cap.read()
  if not ok:break
  if tm<hits[0]-1.5:continue
  cur=cv.cvtColor(img[:,92:332],cv.COLOR_BGR2GRAY)
  def track(img):
   out=[]
   for i in [51,165]:
    block=img[190:202,i:i+45].astype(float)
    g=block[2:8]-block[3:9]
    prob=np.maximum(0,g)**2
    y=(prob*np.arange(6)[:,None]).sum(0)/(prob.sum(0)+1e-8)
    out.append(np.median(y))
   return np.array(out)
  data.append([tm,*(track(cur)-track(ref))])
 z=np.array(data);np.save(root/('edge'+tag+'.npy'),z)
 for name,lo,hi in [('idle',hits[0]-1.5,hits[0]-.2),('play',hits[0],hits[-1]),('end',hits[-1]+.3,1e9)]:
  u=z[(z[:,0]>=lo)&(z[:,0]<hi)]
  if len(u):
   print(tag,name,len(u),np.round(np.median(u[:,1:],0),3),np.round(np.percentile(abs(u[:,1]-u[:,2]),[50,95,100]),3))

