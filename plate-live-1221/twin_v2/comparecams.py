from pathlib import Path
import cv2 as cv,numpy as np,json
from PIL import Image,ImageDraw,ImageFont
root=Path('twin_v2');dst=root/'views'
for tag in ['6126','6352']:
 a=np.load(root/('im'+tag+'.npz'))
 sheet=Image.new('RGB',(1260,1210),'#101923')
 pen=ImageDraw.Draw(sheet)
 def txt(x,y,text,size,color='#e7edf5'):
  pen.text((x,y),text,fill=color,font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',size))
 txt(32,18,'Серия '+tag+'    /    Пластина 150 × 150 мм',30)
 txt(32,72,'Стенд',21,'#89e3d2');txt(646,72,'Isaac Sim 6.2   ·   RTX',21,'#ffc177')
 for i,(name,c) in enumerate(zip(['wrist','left','right'],json.load(open('K60.json')))):
  im=cv.imread(str(dst/(tag+name+'.png')))
  K=np.array(c['K']); D=np.array(c['D'])
  h,w=np.array(im.shape[:2])//2
  xy=np.stack(np.meshgrid(np.arange(w),np.arange(h)),axis=-1).astype('f')
  grid=cv.undistortPoints(xy.reshape(-1,1,2),K,D,P=K).reshape(h,w,2)
  sim=cv.remap(im,grid*2+.5,None,cv.INTER_LINEAR)[:,:,::-1]
  Image.fromarray(sim).save(dst/(tag+name+'-cal.png'))
  o=[92,64,266][i]
  u,v,ww,hh=[(0,115,240,126),(96,139,186,98),(57,119,186,98)][i]
  imgs=[a[str(i)],sim[:,o:o+a[str(i)].shape[1]]]
  y=110+360*i
  txt(32,y,['Кистевая','Левая','Правая'][i],19)
  for j,im in enumerate(imgs):
   crop=im[v:v+hh,u:u+ww]
   sheet.paste(Image.fromarray(crop).resize((580,304),Image.Resampling.LANCZOS),(32+j*614,y+32))
 sheet.save(dst/(tag+'-compare.png'))

