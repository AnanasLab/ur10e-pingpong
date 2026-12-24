"""Side view and delayed observation recorded from identical simulated trajectories."""
from pathlib import Path
import numpy as np,cv2 as cv,subprocess
from PIL import Image, ImageFont,ImageDraw
def mm(v):return f'{v:.1f}'.replace('.',',')
def font(size,bold=False):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
def main():
    d=np.load('camera1152.npz');r=np.load('test30/1152.npz')
    for k in ['events','a','h','obs']:assert np.allclose(d[k],r[k],atol=.000001),k
    e=d['events'][:,0];a=d['a'];h=d['h']*100
    ticks=np.loadtxt('camera1152-time.txt',dtype=int);accepted=np.rint(r['obs'][:,0]*125).astype(int)
    on=set(accepted)
    cap=cv.VideoCapture('camera1152.mp4')
    W,H=1520,802
    output='PingBoost-30cm.mp4'
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',str(W)+'x'+str(H),'-r','60','-i','-','-an','-vcodec','libx264','-preset','fast','-pix_fmt','yuv420p','-crf','16','-movflags','+faststart',output]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    dark='#101820';white='#f3f6f8';muted='#a7b9c7';line='#324452';blue='#6acff0';yellow='#fac575'
    fonts={k:font(*k) for k in [(16,False),(18,False),(20,True),(24,True),(32,True),(44,True)]}
    blank=Image.new('RGB',(W,H),dark)
    f=ImageDraw.Draw(blank)
    def label(x,y,s,size=18,color=white,b=False,anchor='lm'):
        f.text((x,y),s,font=fonts[size,b],fill=color,anchor=anchor)
    label(24,43,'Чеканка до 30 см',32,white,True)
    label(1040,44,'Sorbonne Lab    /    вид сбоку',18,muted,False,'rm')
    label(1072,44,'Камера на запястье',20,white,True)
    label(1496,44,'60 кадр/с',18,muted,False,'rm')
    label(1072,365,'Высота отскока',20,white,True)
    label(1496,365,'см',18,muted,False,'rm')
    for v in [0,10,20,30]:
        y=612-v*6
        f.line((1113,y,1496,y),fill=line if v!=30 else blue,width=1)
        label(1101,y,str(v),16,muted,False,'rm')
    label(1072,663,'Последний отскок',18,muted)
    label(1072,689,'над точкой удара',18,muted)
    f.line((24,737,1496,737),line,width=2)
    label(24,767,'БЕЛЫЙ ШАРИК   /   40 мм',16,muted)
    label(1072,767,'Задержка кадра ≥ 72 мс',16,muted)
    last=-1;im=None
    for j,stamp in enumerate(ticks):
        ok,img=cap.read();assert ok
        now=stamp*.008;idx=np.searchsorted(e,now+1.e-8)
        canvas=blank.copy();f=ImageDraw.Draw(canvas)
        canvas.paste(Image.fromarray(cv.resize(img,(1024,640),interpolation=cv.INTER_AREA)[:,:,::-1]),(24,76))
        ix=np.searchsorted(ticks,stamp-9,side='right')-1
        if ix>=0:
            old=ticks[ix]
            if old!=last:
                im=Image.open(f'test30/1152/{old:04d}.webp').convert('RGB');last=old
            canvas.paste(im,(1072,76))
            valid=old in on
            tag='Измерение' if valid else 'Без измерения'
            col=blue if valid else yellow
            f.rounded_rectangle((1084,273,1286,306),radius=8,fill=dark)
            f.ellipse((1097,284,1107,294),fill=col)
            label(1121,289,tag,18,col)
        else:label(1284,196,'Ожидание кадра',18,muted,False,'mm')
        complete=max(0,idx-1)
        for k in range(len(h)):
            x=1122+k*20
            f.line((x,612,x,618),line,1)
            if k<complete:
                y=612-h[k]*6
                f.rounded_rectangle((x-6,y,x+6,612),radius=3,fill=blue if h[k]>=25 else '#748fa3')
        label(1115,495,'',16)
        label(1122,631,'1',16,muted,False,'mm');label(1482,631,'19',16,muted,False,'mm')
        if complete:label(1496,678,mm(h[complete-1])+' см',44,blue,True,'rm')
        label(310,767,'Удары   '+str(idx)+' / 20',20,white,True)
        label(1040,767,mm(now)+' с',18,white,False,'rm')
        label(1496,767,'×1',18,white,False,'rm')
        f.line((24,737,24+1472*stamp/ticks[-1],737),blue,3)
        proc.stdin.write(canvas.tobytes())
    print('stamps',ticks[-1],ticks[-1]*.008,'last impact',e[-1])
    # The final impact can fall between exposures. Display the registered event at the next output frame.
    if idx<len(e):
        f.rectangle((302,746,560,798),dark)
        label(310,767,'Удары   '+str(len(e))+' / 20',20,white,True)
        f.rectangle((1285,648,1500,710),dark)
        label(1496,678,mm(h[-1])+' см',44,blue,True,'rm')
        f.rounded_rectangle((1476,612-h[-1]*6,1488,612),radius=3,fill=blue)
    for _ in range(42):proc.stdin.write(canvas.tobytes())
    proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':main()
