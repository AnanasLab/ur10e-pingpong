"""A visual test record from two predetermined held-out arcs. No simulated state overlays."""
from pathlib import Path
import numpy as np,cv2 as cv,subprocess
from PIL import Image,ImageFont,ImageDraw
folder=Path('eval')
d=dict(np.load(folder/'results.npz'))
names=['D405  ·  Кисть','D455  ·  Слева','D455  ·  Справа']
windows=np.array([[92,0,240],[64,0,320],[266,0,320]])
font=Path('/usr/share/fonts/truetype/dejavu')
def ft(n,b=False):
    return ImageFont.truetype(str(font/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),n)
head=ft(24,True);base=ft(18);small=ft(15);med=ft(16,True)
def rgb(v):return tuple(bytes.fromhex(v))
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x590','-r','15','-i','-','-an','-vcodec','libx264','-preset','fast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','preview.mp4'],stdin=subprocess.PIPE)
for ep in (2717,2713):
    seq=np.flatnonzero(d['ids']==ep)
    assert len(seq)==60
    trail=[[],[],[]]
    for k,row in enumerate(seq):
        f=cv.imread(f'eval/e{ep}_{k:03}.jpg')[:,:,::-1]
        assert f.shape==(320,960,3) and d['frame'][row]==k
        im=Image.new('RGB',(1200,590),rgb('10151c'));draw=ImageDraw.Draw(im)
        draw.text((24,18),'Чеканка   /   YOLO11n-seg',font=head,fill='white')
        draw.text((1175,23),f'Sorbonne Lab   ·   60 кадров/с   ·   замедлено в 4 раза',anchor='ra',font=base,fill=rgb('b9c5d1'))
        for v in range(3):
            x=24+388*v
            a=d['stats'][row,v];u,w,s=windows[v]
            draw.text((x,73),names[v],font=med,fill=rgb('dbe7ee'))
            draw.text((x+376,74),'240 × 240' if v==0 else '320 × 320',font=small,fill=rgb('9eacb8'),anchor='ra')
            pic=Image.fromarray(f[:,320*v:320*(v+1)]).resize((376,376),Image.Resampling.BICUBIC)
            im.paste(pic,(x,101))
            if a[2]>=.25:
                centre=(int(x+(a[6]-u+.5)*376/s),int(101+(a[7]-w+.5)*376/s))
                if x<=centre[0]<=x+376 and 101<=centre[1]<=477:trail[v].append(centre)
            else:trail[v]=[]
            for l,point in enumerate(trail[v][-11:-1]):
                r=1+l//4
                draw.ellipse([point[0]-r,point[1]-r,point[0]+r,point[1]+r],fill=rgb('ffe25b'),outline=rgb('544014'))
            msg=f"Шарик  {a[2]:.2f}" if a[2]>=.25 else "Шарик не найден"
            draw.text((x,489),msg.replace('.',','),font=small,fill=rgb('ffe16a') if a[2]>=.25 else rgb('a4aab7'))
            msg=f"Накладка  {a[9]:.2f}" if a[9]>=.25 else "Накладка не найдена"
            draw.text((x+376,489),msg.replace('.',','),font=small,anchor='ra',fill=rgb('76ed89'))
        draw.line((24,529,1176,529),fill=rgb('394654'),width=2)
        draw.line((24,529,24+(k+1)*1152/60,529),fill=rgb('7bb4ff'),width=3)
        draw.text((24,547),f'Серия {ep}    ·    '+('Красная сторона' if ep==2717 else 'Чёрная сторона'),font=base,fill='white')
        draw.text((1176,548),f'{k*1000/60:.0f} мс   ·   кадр {k+1:02} / 60',font=base,fill=rgb('b9c5d1'),anchor='ra')
        if k==16:im.save(f'demo-{ep}.jpg',quality=94)
        p.stdin.write(im.tobytes())
p.stdin.close()
assert p.wait()==0
