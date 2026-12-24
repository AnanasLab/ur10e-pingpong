"""Make a timed roll replay and a causal three-camera replay from recorded images."""
import subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image,ImageFont,ImageDraw

bg='#101820';fg='#f6f9fa';soft='#aabfca';line='#30424d';ice='#68e5ca';warm='#ffd087'
@lru_cache(None)
def font(n,b):
    for base,s in [('/System/Library/Fonts/Supplemental/Arial',' Bold'),('/usr/share/fonts/truetype/dejavu/DejaVuSans','-Bold')]:
        f=Path(base+(s if b else '')+'.ttf')
        if f.exists():return ImageFont.truetype(str(f),n)
    raise RuntimeError('Install Arial or DejaVu Sans')
def text(g,x,y,s,n=20,c=fg,b=False,a='lm'):
    g.text((x,y),s,font=font(n,b),fill=c,anchor=a)
def fmt(x,n=1):return f'{x:.{n}f}'.replace('.',',')
@lru_cache(16)
def picture(path):
    with Image.open(path) as im:return im.convert('RGB')
def video(name,frames,rate):
    p=None
    try:
        for j,canvas in enumerate(frames):
            if not p:
                w,h=canvas.size
                p=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(rate),'-i','-','-an','-vcodec','libx264','-preset','fast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',name],stdin=subprocess.PIPE)
            p.stdin.write(canvas.tobytes())
    finally:
        if p:
            p.stdin.close()
            if p.wait()!=0:raise RuntimeError(name)
def turn():
    v=np.loadtxt('flip1.csv',delimiter=',',skiprows=1)
    times=np.loadtxt('roll/pose.csv',delimiter=',')
    ticks=times[:,0].astype(int)
    assert ticks[0]==0 and ticks[-1]==len(v)
    idx=ticks[1:]-1
    np.testing.assert_allclose(v[idx,3],times[1:,1],atol=.001)
    np.testing.assert_allclose(v[idx,7:10],times[1:,2:],atol=.00001)
    page=Image.new('RGB',(1320,774),bg);g=ImageDraw.Draw(page)
    text(g,24,36,'Переворот ракетки',31,fg,True)
    text(g,1296,36,'Sorbonne Lab     /     J6     /     скорость воспроизведения ×1',19,soft,False,'rm')
    for i,k in enumerate(('левая','правая')):
        text(g,24+644*i,90,'D455   ·   '+k,19,soft)
    for x,t in [(24,'Время движения'),(282,'Поворот лопасти'),(546,'Зазор до короба'),(828,'Минимальный зазор')]:
        text(g,x,594,t,18,soft)
    text(g,1296,594,'Захват',18,soft,False,'rm')
    g.line((28,701,1292,701),line,6)
    for a in (0,45,90,135,180):
        x=28+round(a*1264/180)
        g.line((x,689,x,714),soft,2)
        text(g,x,741,f'{a}°',17,soft,False,'mm' if a<180 else 'rm')
    for j,k in enumerate(ticks):
        canvas=page.copy();g=ImageDraw.Draw(canvas)
        for i,key in enumerate(('left','right')):
            im=picture(f'roll/{key}-{k:03}.jpg')
            box=(84,60,720,510) if i==0 else (0,60,636,510)
            canvas.paste(im.crop(box),(24+i*644,112))
        angle=times[j,1]
        text(g,24,643,fmt(k*.008,3)+' с',33,fg,True)
        text(g,282,643,fmt(angle,2)+'°',33,ice,True)
        text(g,546,643,(fmt(v[k-1,4]*1000)+' мм') if k else '—',33,fg,True)
        text(g,828,643,(fmt(v[:k,4].min()*1000)+' мм') if k else '—',33,warm,True)
        text(g,1296,643,'Удерживает' if not k or v[k-1,5] else 'Разомкнут',26,ice,True,'rm')
        x=28+round(1264*angle/180)
        g.line((28,701,x,701),ice,6);g.ellipse((x-9,692,x+9,710),fill=ice)
        yield canvas
def bounce():
    d=dict(np.load('three/0.npz'))
    t=d['events'][:,0];h=d['h']*100;a=d['a'];u=d['issued'];matched=d['matched']
    assert len(t)==20 and np.all(abs(h[-5:]-30)<=5)
    page=Image.new('RGB',(1320,846),bg);g=ImageDraw.Draw(page)
    text(g,24,35,'Чеканка по трём камерам',30,fg,True)
    text(g,1296,35,'Sorbonne Lab    /    попытка 0    /    случайные задержки',18,soft,False,'rm')
    for x,y,s in [(24,87,'D455   ·   левая   ·   15 Гц'),(668,87,'D455   ·   правая   ·   15 Гц'),(24,450,'D405   ·   на кисти   ·   60 Гц')]:
        text(g,x,y,s,19,soft)
    text(g,668,450,'Удары',18,soft);text(g,842,450,'Последний отскок',18,soft)
    text(g,1075,450,'Пары с D405  ·  Л / П',18,soft)
    text(g,668,563,'Высота отскоков, см',20,fg,True)
    text(g,1296,563,'Цель 25–35 см',18,ice,False,'rm')
    Y=lambda v:round(780-v*4.7)
    g.rectangle((710,Y(35),1295,Y(25)),fill='#183c3e')
    for v in (0,10,20,30,40):
        g.line((710,Y(v),1295,Y(v)),line,1)
        text(g,699,Y(v),str(v),16,soft,False,'rm')
    text(g,710,810,'1-й отскок',16,soft)
    text(g,1295,810,'19-й отскок',16,soft,False,'rm')
    for j in range(int(np.ceil(a[-1,0]*60))+1):
        now=min(a[-1,0],j/60)
        step=np.searchsorted(u[:,0],now*1000+1e-6,side='right')-1
        decision=u[step,0] if step>=0 else -1
        canvas=page.copy();g=ImageDraw.Draw(canvas)
        for i,side in enumerate(['left','right','wrist']):
            if i<2:
                m=d[side];stamp=int(m[m[:,1]<=decision,0].max(initial=-1));prefix=side+'-'
                x,y,w,hpic=24+i*644,110,636,304
            else:
                stamp=int(u[step,1]) if step>=0 else -1;prefix=''
                x,y,w,hpic=24,474,608,344
            if stamp>=0:
                im=picture('three/frames/'+prefix+f'{stamp:05}.webp')
                if i<2:im=im.crop((2,0,638,304))
                else:im=im.resize((w,hpic),Image.Resampling.LANCZOS)
                canvas.paste(im,(x,y))
                text(g,x+w-(24 if i==0 else 0),y-23,'Возраст кадра  '+str(round(1000*now-stamp))+' мс',17,fg,False,'rm')
            else:
                g.rectangle((x,y,x+w-1,y+hpic-1),fill='#1c2b36')
                text(g,x+w//2,y+hpic//2,'Ожидание кадра',18,soft,False,'mm')
        tick=int(np.searchsorted(t,now+1e-8,side='right'));num=max(0,tick-1)
        used=matched[matched[:,0]*1000<=decision+1e-6,2]
        text(g,668,500,f'{tick} / 20',33,fg,True)
        text(g,842,500,fmt(h[num-1])+' см' if num else '—',33,ice,True)
        text(g,1075,500,f'{sum(used==1)} / {sum(used==2)}',33,fg,True)
        for n,z in enumerate(h[:num]):
            x=726+round(n*552/18)
            g.rounded_rectangle((x-9,Y(z),x+9,780),radius=3,fill=ice if 25<=z<=35 else warm)
        yield canvas
def main():
    for src,fn,rate in [(turn,'Flip180',25),(bounce,'PingThree',60)]:
        video(fn+'.mp4',src(),rate)
if __name__=='__main__':main()
