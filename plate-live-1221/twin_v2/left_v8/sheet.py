from pathlib import Path
import numpy as np,cv2 as cv,csv
root=Path("twin_v2/left_v8")
rng=np.random.default_rng(85942)
rows=[]
for f in sorted(root.glob("cand-real-*.npz"))[25:]:
 b=np.load(f)['b'];d=Path("logs")/f.stem[5:]
 ok=np.where((b[:,18]>.5)&(b[:,16]>10)&(b[:,16]<26)&(b[:,15]<190))[0]
 if len(ok)<5:continue
 t=np.loadtxt(d/'left.csv',skiprows=1,delimiter=',')[:,2]
 v=cv.VideoCapture(str(d/'left.mp4'))
 for i in sorted(rng.choice(ok,5,replace=False)):
  j=int(abs(t-b[i,2]).argmin());v.set(1,j);ok,x=v.read()
  if not ok:continue
  rows.append((f.name,i,x[:220,64+60:64+260].copy()))
 v.release()
rng.shuffle(rows)
print(len(rows))
for k in range(2):
 a=rows[48*k:48*k+48]
 for i,(_,_,im) in enumerate(a):cv.putText(im,str(i),(0,217),cv.FONT_HERSHEY_SIMPLEX,.42,(0,255,0),1)
 cv.imwrite(str(root/f'grid{k}.jpg'),np.vstack([np.hstack([r[2] for r in a[j:j+8]]) for j in range(0,48,8)]),[cv.IMWRITE_JPEG_QUALITY,94])
with open(root/'grid.csv','w') as f:csv.writer(f).writerows([r[:2] for r in rows])
