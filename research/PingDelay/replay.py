"""Render a 60 Hz replay using exactly the frames available at decision time. No re-detection."""
import subprocess,sys
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFont,ImageDraw
@lru_cache(None)
def font(size,bold):
    for base,d in [('/System/Library/Fonts/Supplemental/Arial',' Bold'),('/usr/share/fonts/truetype/dejavu/DejaVuSans','-Bold')]:
        f=Path(base+(d if bold else '')+'.ttf')
        if f.exists():return ImageFont.truetype(str(f),size)
    raise RuntimeError('Install Arial or DejaVu Sans')
def fmt(x,n=1):return f'{x:.{n}f}'.replace('.',',')
@lru_cache(8)
def img(name):return Image.open(name).convert('RGB').resize((848,480),Image.Resampling.LANCZOS)
def main(test=False,random=False):
    base=Path('color/target25')
    d=np.load('sweep/random/0.npz' if random else base/'1152.npz')
    frames=Path('sweep/frames') if random else base/'1152'
    out='PingRandom.mp4' if random else 'PingDelay.mp4'
    t=d['events'][:,0];h=d['h']*100;a=d['a'];u=d['issued'];m=d['applied']
    assert random or (len(t)==20 and np.all(abs(h[-5:]-30)<=5))
    assert all((frames/f'{int(s):05}.webp').exists() for s in d['exposures'][:,0])
    accepted=set(np.rint(d['obs'][:,0]*1000))
    bg='#0b141e';fg='#f1f5f8';muted='#a3b6c8';line='#2b4052';ice='#6ce2d2';amber='#ffbd73'
    w,H=1328,798
    page=Image.new('RGB',(w,H),bg);f=ImageDraw.Draw(page)
    def txt(x,y,text,n=18,tone=fg,bold=False,anchor='lm'):
        f.text((x,y),text,font=font(n,bold),fill=tone,anchor=anchor)
    txt(24,36,'Чеканка с переменной задержкой' if random else 'Чеканка до 30 см',28,fg,True)
    txt(872,36,'Sorbonne Lab    /    SceneAtlas   ·   Clear',19,muted,False,'rm')
    txt(902,36,'D405    /    424 × 240    /    60 кадров/с',19,muted)
    txt(902,100,'Удары',19,muted);txt(1093,100,'Последний отскок',19,muted)
    txt(902,218,'Высота отскоков',20,fg,True);txt(1303,218,'цель 25–35 см',17,ice,False,'rm')
    f.rectangle((949,265,1304,315),fill='#143b3c')
    for v in [0,10,20,30]:
        y=440-5*v;f.line((949,y,1304,y),line,width=1)
        txt(935,y,str(v),16,muted,False,'rm')
    txt(950,465,'1',15,muted);txt(1303,465,'19',15,muted,False,'rm')
    f.line((902,495,1304,495),line,1)
    txt(902,531,'Исполняемая команда' if random else 'Съёмка → расчёт → команда',19,fg,True)
    if not random:txt(902,565,'Камера 70 мс  ·  Команда 70 мс',18,muted)
    txt(24,613,'Высота шарика в симуляции',20,fg,True)
    txt(1304,613,'Отсчёт от исходной плоскости ракетки, см',17,muted,False,'rm')
    X=lambda tt:round(62+tt*1241/a[-1,0])
    Y=lambda z:round(743-300*z)
    for v in [0,15,30]:
        y=Y(v/100)
        txt(47,y,str(v),15,muted,False,'rm');f.line((62,y,1303,y),line,1)
    for j in np.arange(0,a[-1,0],1):
        txt(X(j),773,str(int(j))+' с',15,muted,False,'mm')
    if not test:
        cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{H}','-r','60','-i','-','-an','-vcodec','libx264','-preset','fast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',out]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    end=int(np.ceil(a[-1,0]*60))
    for j in ([end] if test else range(end+1)):
        now=min(a[-1,0],j/60)
        step=np.searchsorted(u[:,0],now*1000+1.e-6,side='right')-1
        stamp=int(u[step,1]) if step>=0 else -1
        count=int(np.searchsorted(t,now+1.e-6,side='right'))
        nh=max(0,count-1)
        canvas=page.copy();f=ImageDraw.Draw(canvas)
        if random:
            current=np.searchsorted(m[:,0],now*1000+1.e-6,side='right')-1
            active=m[current,1]
            if active>=0:
                k=np.searchsorted(m[:,1],active)
                lag=round(m[k,0]-active)
                if m[k,2]>=0:
                    age=round(active-m[k,2])
                    status=f'Кадру {age} мс при расчёте  ·  Лаг {lag} мс'
                else:status=f'Первый взмах  ·  Лаг {lag} мс'
            else:status='Ожидание первой команды'
            txt(902,565,status,18,muted)
        if stamp>=0:
            canvas.paste(img(frames/f'{stamp:05}.webp'),(24,74))
        else:txt(448,305,'Ожидание первого кадра',20,muted,False,'mm')
        txt(24,577,'Кадр принят детектором' if stamp in accepted else 'Нет принятой оценки',18,ice if stamp in accepted else amber)
        if stamp>=0:txt(872,577,'Съёмка  '+fmt(stamp/1000,3)+' с      Сейчас  '+fmt(now,3)+' с',18,muted,False,'rm')
        txt(902,153,str(count)+' / 20',38,fg,True)
        txt(1093,153,fmt(h[nh-1])+' см' if nh else '—',38,ice,True)
        for k,b in enumerate(h[:nh]):
            x=959+18.6*k
            f.rounded_rectangle((x-6,440-5*b,x+6,440),radius=3,fill=ice if 25<=b<=35 else '#7991a7')
        pts=[(X(tt),Y(z-.02)) for tt,z in a[:np.searchsorted(a[:,0],now,side='right'),[0,3]]]
        if len(pts)>1:f.line(pts,ice,width=3)
        x,y=pts[-1];f.ellipse((x-4,y-4,x+4,y+4),fg)
        if test:canvas.save('preview-random.png' if random else 'preview.png');return
        proc.stdin.write(canvas.tobytes())
    for _ in range(50):proc.stdin.write(canvas.tobytes())
    proc.stdin.close();assert proc.wait()==0
    print(end+51,'frames, last contact',t[-1])
if __name__=='__main__':main('--test' in sys.argv,'--random' in sys.argv)
