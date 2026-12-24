import csv, numpy as np,cv2 as cv,shutil,sys
from pathlib import Path
from scipy.signal import find_peaks
from scipy.interpolate import PchipInterpolator
cv.setNumThreads(1)
w=Path("twin_v2/real_yolo");left=w.parent/'left_v8'
def make(item):
 j,row=item;name=row['session'];d=Path("logs")/name
 group=row['group']
 rng=np.random.default_rng(541+j)
 a=np.load(left/('cand-'+name+'.npz'));p=a['pred'];b=a['b'];ts=b[:,2]
 x,y,ww,h,c=p.transpose(2,0,1)
 good=(x>65)&(x<245)&(y<228)&(ww>15)&(ww<30)&(h>14)&(h<36)&(abs(ww-h)<10)&(c>.045)
 z=p[np.arange(len(p)),(good*c).argmax(1)].copy()
 ok=good.any(1)
 # local neighbours confirm an anchor
 for k in np.where(ok)[0]:
  ix=np.arange(max(k-3,0),min(k+4,len(z)))
  ok[k]=sum(ok[ix]&(abs(z[ix,0]-z[k,0])<12)&(abs(z[ix,1]-z[k,1])<57))>=3
 if sum(ok)<5:return []
 u=np.unique(ts[ok],return_index=True)
 vals=z[ok][u[1]]
 center=PchipInterpolator(u[0],vals[:,:2],extrapolate=False)(ts)
 ry=b[:,15];rok=(b[:,18]>.32)&(b[:,16]>10)&(b[:,16]<27)&(b[:,14]>70)&(b[:,14]<290)
 if sum(rok)<5:return []
 right=np.interp(ts,b[rok,3],ry[rok])
 peaks=find_peaks(right,distance=10,prominence=55)[0]
 for k in peaks:
  # predict contact pixel by intersecting two independent short arcs
  preds=[]
  for sign in [-1,1]:
   dt=(ts-ts[k])*sign
   ix=np.where(ok&(dt>.026)&(dt<.145))[0]
   if len(ix)<3:break
   v=dt[ix]
   if np.ptp(v)<.03:break
   coef=np.polyfit(v,z[ix,1]+1800*v*v,1)
   if not -1700<coef[0]<-380:break
   preds.append(coef)
  if len(preds)==2:
   l,r=preds
   cross=(l[1]-r[1])/(l[0]+r[0])
   if abs(cross)>.030:continue
   for i in range(max(0,k-4),min(len(z),k+5)):
    t=ts[i]-ts[k]
    if not ok[i]:center[i,1]=np.polyval(l if t<cross else r,abs(t) if t*(t-cross)>=0 else -abs(t))-1800*t*t
 t=np.loadtxt(d/'left.csv',delimiter=',',skiprows=1)[:,2]
 ids=np.searchsorted(t,ts-.0001).clip(0,len(t)-1)
 sel={}
 for i,(xx,yy) in enumerate(center):
  if not (72<xx<236 and 14<yy<215):continue
  if not ok[i] and (np.min(abs(ts[ok]-ts[i]))>.07 or (yy<120 and not rok[i])):continue
  if yy<115 and rng.random()>.38:continue
  sel[ids[i]]=i
 # pre-serve negatives where confident right and wrist detections are absent
 raw=np.fromfile(d/'detections.bin').reshape(-1,19)
 neg=raw[(raw[:,2]<ts[0]-1.2)&(raw[:,18]<.03)&(raw[:,8]<.03)&(raw[:,2]>t[0])&(raw[:,13]<.25)]
 for r in neg[::35][:8]:sel[np.argmin(abs(t-r[2]))]=-1
 if not sel:return []
 cap=cv.VideoCapture(str(d/'left.mp4'));cap.set(1,int(min(sel)))
 out=[]
 for n in range(min(sel),max(sel)+1):
  if not cap.grab():break
  if n not in sel:continue
  _,im=cap.retrieve();im=im[:320,64:384].copy();i=sel[n]
  poly='';conf=-1;cx=cy=radius=0
  if i>=0:
   cx,cy=center[i];conf=float(z[i,4]) if ok[i] else 0.
   radius=np.clip((z[i,2]+z[i,3])/4,9,14) if ok[i] else 12.8-.014*cy
   # fit a bright desaturated disk inside the trajectory corridor
   X,Y=int(cx),int(cy)
   if Y<20:continue
   a=im[Y-20:Y+21,X-20:X+21].astype('f');gray=a.mean(2)
   whites=(gray>165)&(a.max(2)-a.min(2)<78)
   if not ok[i] or conf<.3:
    dy,dx=np.mgrid[-20:21,-20:21];rr=dx*dx+dy*dy
    kernel=((rr<(radius-.7)**2)*1.).astype('f')
    ring=((rr>(radius+1)**2)&(rr<(radius+5)**2)).astype('f')
    white=cv.filter2D(whites.astype('f'),-1,kernel/kernel.sum())
    score=white-.65*cv.filter2D(whites.astype('f'),-1,ring/ring.sum())-.002*rr
    iy,ix=np.unravel_index(score.argmax(),score.shape)
    if white[iy,ix]<.60 or score[iy,ix]<.33 or rr[iy,ix]>81:continue
    cx=X+ix-19.5;cy=Y+iy-19.5
   elif whites[14:27,14:27].mean()<.45:continue
   phi=np.arange(24)*np.pi/12
   poly='0 '+' '.join('%.6f'%v for v in (np.stack((cx+radius*np.cos(phi),cy+radius*np.sin(phi)),1)/320).flatten())+'\n'
  key=f'{j:02}_{n:06}'
  cv.imwrite(str(w/'data/images'/group/(key+'.jpg')),im,[cv.IMWRITE_JPEG_QUALITY,96])
  (w/'data/labels'/group/(key+'.txt')).write_text(poly)
  out.append([name,group,key,cx,cy,radius,conf])
 cap.release()
 return out
if __name__=='__main__':
 import multiprocessing as mp
 rows=list(csv.DictReader(open(left/'split.csv')))
 for j,r in enumerate(rows):r['group']='test' if r['split']!='train_pool' else 'val' if j in (3,8,16,22) else 'train'
 assert len(set(r['session'] for r in rows))==len(rows)==47
 with open(w/'split.csv','w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 for g in ['train','val']:
  for sub in ['images','labels']:(w/'data'/sub/g).mkdir(parents=True,exist_ok=True)
 with mp.Pool(5) as pool:out=pool.map(make,[(j,r) for j,r in enumerate(rows) if r['group']!='test'])
 with open(w/'labels.csv','w') as f:
  for block in out:csv.writer(f).writerows(block)
 print(list(map(len,out)))
 v=next(Path('../policy125/runs').glob('vision40-*'))
 files=sorted((v/'data/images/train').glob('*.jpg'))
 rng=np.random.default_rng(321)
 for f in rng.choice(files,min(2100,len(files)),replace=False):
  f=Path(f)
  for sub,ext in [('images','.jpg'),('labels','.txt')]:
   src=v/'data'/sub/'train'/(f.stem+ext)
   if src.exists():shutil.copyfile(src,w/'data'/sub/'train'/src.name)
 print('READY')

