from pool import *
import cv2 as cv
from collections import Counter
from pathlib import Path
import shutil
cv.setNumThreads(1)
samples=[];previews=[]
for g in ('train','val'):
 for typ in ('images','labels'):
  (w/'hard'/typ/g).mkdir(exist_ok=True,parents=True)
  for f in (w/'data'/typ/g).glob('*.*'):
   shutil.copyfile(f,w/'hard'/typ/g/f.name)
for j,r in enumerate(rows):
 g=r['group']
 if g=='test':continue
 name=r['session'];d=Path("logs")/name
 b,t,ep,st=read(name)
 ref=np.load(w/('pool-'+name+'.npy'))
 stamps=np.loadtxt(d/'left.csv',skiprows=1,delimiter=',')[:,2]-ep-.0170856425
 sel={}
 for h in ref:
  if abs(h[6]-.02)>.009 or h[7]>.004:continue
  for i in np.where(abs(stamps-h[0])<=.051)[0]:
   tau=stamps[i]-h[0]
   pos=h[1:4]+tau*(h[10:13] if tau<0 else h[13:16])-[0,0,4.905*tau**2]
   cx,cy=project(pos,1)[0]-[64,0]+.5
   T=np.array(CAMS[1]['T']);rad=.02*CAMS[1]['K'][0][0]/((pos-T[:3,3])@T[:3,2])
   if min(cx,320-cx,cy,320-cy)>36:sel[i]=(cx,cy,rad,tau)
 if not sel:continue
 cap=cv.VideoCapture(str(d/'left.mp4'));cap.set(1,int(min(sel)))
 for i in range(min(sel),max(sel)+1):
  if not cap.grab():break
  if i not in sel:continue
  _,im=cap.retrieve();im=im[:320,64:384].copy()
  x,y,rad,tau=sel[i]
  a,b0=round(x),round(y)
  if im[b0-5:b0+6,a-5:a+6].mean()<135:continue
  phi=np.arange(24)*np.pi/12
  poly='0 '+' '.join('%.6f'%v for v in (np.stack((x+rad*np.cos(phi),y+rad*np.sin(phi)),1)/320).flatten())+'\n'
  key=f'{j:02}_{i:06}'
  for k in range(1+int(g=='train' and abs(tau)<.024)):
   file=key if k==0 else 'again'+key
   cv.imwrite(str(w/'hard/images'/g/(file+'.jpg')),im,[cv.IMWRITE_JPEG_QUALITY,96])
   (w/'hard/labels'/g/(file+'.txt')).write_text(poly)
  samples.append([name,g,key,x,y,rad,tau])
  if abs(tau)<.009:
   cv.circle(im,(a,b0),round(rad),(0,255,0),1)
   previews.append(im[b0-36:b0+36,a-36:a+36])
 cap.release()
with open(w/'hard.csv','w') as f:csv.writer(f).writerows(samples)
rng=np.random.default_rng(104)
ims=[previews[i] for i in rng.choice(len(previews),60,replace=False)]
cv.imwrite(str(w/'hardcheck.png'),np.vstack([np.hstack(ims[i:i+10]) for i in range(0,60,10)]))
print(Counter(r[1] for r in samples),len(previews))

