"""Draw a data figure using the per-contact simulation logs."""
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
from pathlib import Path
import numpy as np, json,sys
@lru_cache(None)
def font(s,b):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',s*2)
page=Image.new('RGB',(2400,1440),'#f4f6fa')
p=ImageDraw.Draw(page)
ink='#16273a';muted='#4f6479';rule='#dfe7ee';slate='#657992';mint='#008272';blue='#2359cd'
def label(x,y,t,size=15,color=ink,b=False,anchor='lm'):
    p.text((x*2,y*2),t,font=font(size,b),fill=color,anchor=anchor)
def line(a,b,c=rule,w=1):
    p.line([round(z*2) for z in (*a,*b)],fill=c,width=round(w*2))
def dot(x,y,r,c):
    p.ellipse(((x-r)*2,(y-r)*2,(x+r)*2,(y+r)*2),fill=c)
def box(x,y,w,h,c,r=10):
    p.rounded_rectangle((x*2,y*2,(x+w)*2,(y+h)*2),r*2,fill=c)
label(42,42,'Как разгон ракетки влияет на высоту отскока',30,ink,True)
label(43,81,'Симуляция  •  400 одинаковых стартов с калибровкой хвата  •  e = 0,729  •  старт по первому отскоку',17,muted)
preview='--preview' in sys.argv
name='high0' if preview else 'raised'
middle='before' if preview else 'tuned'
labels=[('before','Исходные веса',slate), (middle,'PPO, прежние лимиты',blue), (name,'PPO, лимиты ×1,5',mint)]
if preview:labels=[labels[0],('high0','Те же веса, лимиты ×1,5',mint)]
for i,(f,t,c) in enumerate(labels):
    x=[48,365,730][i]
    line((x,124),(x+36,124),c,3)
    label(x+48,124,t,17,c,True)
for i in (0,1):
    x=36+i*575
    box(x,154,553,398,'#ffffff',14)
    label(x+25,188,['Скорость накладки, м/с','Высота отскока, см'][i],21,ink,True)
    label(x+25,217,['Медиана по ударам 2–6, ноль по времени — контакт','Медиана среди серий, дошедших до возврата'][i],14,muted)
    def X(k):return x+67+455*(k+160)/240 if i==0 else x+67+455*(k-1)/9
    def Y(z):return 474-228*(z+.4)/.9 if i==0 else 474-228*z/40
    if i:box(X(1),Y(35),455,Y(25)-Y(35),'#e6f6ef',0)
    for v in ([0,.2,.4,-.2,-.4] if i==0 else [0,10,20,30,40]):
        line((x+67,Y(v)),(x+522,Y(v)),rule if v else '#9aabbc')
        label(x+55,Y(v),str(v).replace('.',','),14,muted,anchor='rm')
    if i==0:line((X(0),246),(X(0),474),'#8b9aaf')
    for v in ([-160,-120,-80,-40,0,40,80] if i==0 else range(1,11)):
        label(X(v),494,str(v).replace('-','−'),14,muted,anchor='mm')
    label(x+295,526,'Время от контакта, мс' if not i else 'Номер полного возврата',15,muted,anchor='mm')
    for f,t,c in labels:
        if not i:
            a=np.load('profiles/'+f+'-speed.npz'); ix=(a['times']>=-160)&(a['times']<=80)
            u=a['times'][ix]; v=np.nanmedian(a['speed'][1:6,:,:,0].reshape(-1,34)[:,ix],axis=0)
        else:
            u=range(1,11);v=np.nanmedian(np.load('profiles/'+f+'.npz')['peaks'],axis=0)*100
        pts=[(X(k),Y(val)) for k,val in zip(u,v) if np.isfinite(val)]
        for p0,p1 in zip(pts,pts[1:]):line(p0,p1,c,2.8)
        if i:
            for point in pts:dot(*point,3.7,c)
        else:dot(X(0),Y(v[list(u).index(0)]),4,c)
box(36,568,1128,82,ink)
for j,(f,t,c) in enumerate(labels):
    x=[63,390,767][j]
    a=np.load('profiles/'+f+'.npz')
    label(x,593,t,15,'#c6d1e0')
    s=np.nanmedian(a['contacts'][:,1:6,1])
    k=int((a['band']>=5).sum())
    label(x,626,(f'{s:.3f} м/с     {k} из 400').replace('.',','),22,'white',True)
label(40,678,'Внизу указаны скорость при контакте и число серий с пиками 6–10 в диапазоне 25–35 см. Зелёная полоса показывает цель.',15,muted)
label(40,701,'Для повышенных лимитов расчёт удара использует 0,78. Физические возможности стенда в этом тесте не проверялись.',15,muted)
page.save('preview.png' if preview else 'result.png')
