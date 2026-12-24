"""Empirical count distribution and discrete survival curves. No extrapolation."""
import numpy as np, json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
rows=json.loads(Path('series.json').read_text())
x=np.array([r['bounces'] for r in rows])
e=np.array([r['e_center'] for r in rows])
assert len(x)==100 and min(x)>=0 and max(x)<=10000
def fmt(v):
    return f'{int(v):,}'.replace(',',' ') if int(v)==v else f'{v:,.1f}'.replace(',',' ').replace('.',',')
S=2; W=1230; H=883
im=Image.new('RGB',(W*S,H*S),'#FAFBFD')
d=ImageDraw.Draw(im)
ink='#132B42'; muted='#445E73'; grey='#DCE4EC'; blue='#1460BB'; red='#BF4B25'; teal='#007669';violet='#83499C'
@lru_cache(None)
def font(z,b):
    path=Path('/System/Library/Fonts/Supplemental')/('Arial Bold.ttf' if b else 'Arial.ttf')
    return ImageFont.truetype(str(path) if path.exists() else ('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf'),z*S)
def txt(a,b,s,z=17,cl=ink,bold=False,anchor='lm'):
    d.text((a*S,b*S),s,font=font(z,bold),fill=cl,anchor=anchor)
def line(points,col=grey,w=1):
    d.line([(round(a*S),round(b*S)) for a,b in points],fill=col,width=round(S*w),joint='curve')
def rect(a,b,c,z,col):
    d.rectangle((S*a,S*b,S*c,S*z),fill=col)
def key(a,b,title,color):
    line([(a,b),(a+24,b)],color,3.5)
    txt(a+32,b,title,16)
L=86; R=1182
txt(48,45,'Сколько подбросов выдержала ракетка',32,ink,True)
txt(R,46,'100 серий   /   симуляция без RGB',19,muted,False,'rm')
med=np.median(x)
txt(48,91,'Медиана '+fmt(med)+'   ·   До 1 000 дошли '+str(sum(x>=1000))+'   ·   До 5 000 дошли '+str(sum(x>=5000))+'   ·   До лимита 10 000 дошли '+str(sum(x==10000)),20)
txt(48,150,'Число серий по длине',21,ink,True)
txt(R,149,'Интервалы по 1 000 отскоков, правый край исключён',16,muted,False,'rm')
freq=np.bincount(x//1000,minlength=11)
assert freq.sum()==100
ymax=5*max(3,(max(freq)+7)//5)
Y=lambda n:378-181*n/ymax
for j in range(0,ymax+1,5 if ymax<=35 else 10):
    line([(L,Y(j)),(R,Y(j))]);txt(L-14,Y(j),str(j),16,muted,False,'rm')
step=(R-L)/11
for i,n in enumerate(freq):
    u=L+(i+.5)*step
    if n:rect(u-step*.353,Y(n),u+step*.353,378,blue if i<10 else muted)
    txt(u,Y(n)-14,str(n),18,ink,True,'mm')
    txt(u,401,(f'{i}–{i+1}' if i<10 else '10+'),17,muted,False,'mm')
txt((L+R)/2,432,'Тысяч полных подбросов',16,muted,False,'mm')
txt(48,482,'Доля серий, дошедших до порога',21,ink,True)
key(505,482,'Все 100',ink);key(622,482,'e < 0,82  ('+str(sum(e<.82))+')',red)
key(789,482,'0,82 ≤ e < 0,90  ('+str(sum((e>=.82)&(e<.9)))+')',teal)
key(1027,482,'e ≥ 0,90  ('+str(sum(e>=.90))+')',violet)
X=lambda n:L+(R-L)*n/10000
Z=lambda percent:754-2.28*percent
for y in (0,25,50,75,100):
    line([(L,Z(y)),(R,Z(y))]);txt(L-14,Z(y),str(y)+'%',16,muted,False,'rm')
for j in range(0,10001,1000):
    line([(X(j),Z(0)),(X(j),Z(100))])
    txt(X(j),778,fmt(j),16,muted,False,'mm')
for g,col in [(x[e<.82],red),(x[(e>=.82)&(e<.9)],teal),(x[e>=.90],violet),(x,ink)]:
    pts=[(X(0),Z(100))]
    for value in sorted(set(g)):
        if value==10000:continue
        a=X(value+1)
        pts.extend([(a,pts[-1][1]),(a,Z(100*np.mean(g>value)))])
    pts.append((X(10000),pts[-1][1]))
    line(pts,col,3 if col==ink else 2)
txt((L+R)/2,807,'Полных подбросов подряд',16,muted,False,'mm')
txt(48,855,'e — восстановление в центре ракетки. Засчитаны полёты от 200 мс. 10 000+ означает остановку по лимиту.',17,muted)
im.save('distribution.png')
im.resize((W,H),Image.Resampling.LANCZOS).save('../../work/ping100-inspect.png')
