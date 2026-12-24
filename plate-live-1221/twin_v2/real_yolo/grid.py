from truth import *
import cv2 as cv
rng=np.random.default_rng(55319)
items=[]
for name in sessions:
 d=Path("logs")/name;b,t,ep,st=read(name)
 ref=np.load(w/('ref-'+name+'.npy'))
 ids=np.arange(len(ref));rng.shuffle(ids)
 stamps=np.loadtxt(d/'left.csv',skiprows=1,delimiter=',')[:,2]
 v=cv.VideoCapture(str(d/'left.mp4'))
 for k in ids[:8]:
  h=ref[k];i=np.argmin(abs(t[:,1]-h[0]));dt=t[i,1]-h[0]
  if abs(dt)>.015:continue
  pos=h[1:4]+dt*(h[10:13] if dt<0 else h[13:16])-[0,0,4.905*dt**2]
  x,y=np.rint(project(pos,1)[0]-[64,0]).astype(int)
  j=abs(stamps-b[i,2]).argmin()
  v.set(1,int(j));ok,im=v.read()
  if not ok or min(x,y,320-x,320-y)<40:continue
  crop=im[y-40:y+40,x+24:x+104].copy()
  items.append((name,i,x-40,y-40,crop))
 v.release()
rng.shuffle(items);print(len(items))
with open(w/'centers.csv','w') as f:csv.writer(f).writerows([r[:-1] for r in items])
canvas=np.zeros((80*((len(items)+9)//10),800,3),np.uint8)
for k,(*_,im) in enumerate(items):
 y,x=divmod(k,10);canvas[80*y:80*y+80,80*x:80*x+80]=im
cv.imwrite(str(w/'centers.png'),canvas)

