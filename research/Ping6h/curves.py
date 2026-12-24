from PIL import Image, ImageFont, ImageDraw
from pathlib import Path
import csv, json, datetime as dt
from functools import lru_cache
from statistics import mean
import os
os.chdir(Path(__file__).resolve().parent)
data=list(map(json.loads,open('remote/run/metrics.jsonl')))
rows=[a for a in data if a['event']=='validation']
best=max(rows,key=lambda r:(r['val']['stable'],r['val']['ge10']))
assert data[-1]['event']=='finished' and best['update']==data[-1]['best_update']==9897
assert len(rows)==120
def clock(r):return dt.datetime.fromtimestamp(r['unix_s'],dt.timezone(dt.timedelta(hours=3))).strftime('%H:%M:%S')
with open('validation.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['time_msk','elapsed_s','update','steps','n','ten','stable','stable_pct','ten_pct','stress_stable_pct','cm10','missing_pct','gap95_ms','e075_082_pct','e082_090_pct','e090_098_pct','acc45_50_pct','acc50_55_pct','acc55_60_pct'])
    for r in rows:
        v=r['val']
        w.writerow([clock(r),r['elapsed_s'],r['update'],r['steps'],v['n'],v['ge10'],v['stable'],100*v['stable_rate'],100*v['ge10']/v['n'],100*r['stress']['stable_rate'] if r['stress'] else '',v['cm10'],100*v['missing'],v['gap95_ms'],*[100*z/y for x,y,z in v['by_e']],*[100*z/y for _,x,y,z in v['by_acc']]])
W,H=1160,805
S=2
im=Image.new('RGB',(W*S,H*S),'#F8FAFD')
d=ImageDraw.Draw(im)
ink='#16273E';muted='#52647A';grid='#D8E1EA';blue='#155DD4';teal='#008473';orange='#C0511D';purple='#7850AC'
@lru_cache(None)
def font(sz,b):
    return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if b else '')+'.ttf',sz*S)
def txt(x,y,s,z=17,c=ink,b=False,a='lm'):
    d.text((x*S,y*S),s,font=font(z,b),fill=c,anchor=a)
def line(pts,c=grid,w=1):
    d.line([(round(x*S),round(y*S)) for x,y in pts],fill=c,width=int(w*S),joint='curve')
def dot(x,y,c,r=4):
    d.ellipse(((x-r)*S,(y-r)*S,(x+r)*S,(y+r)*S),fill=c)
def key(x,y,c,s):
    line([(x,y),(x+26,y)],c,3)
    txt(x+35,y,s,17)
X=lambda r:86+1027*r['elapsed_s']/21600
def axes(y,h,lo,step):
    Y=lambda v:y+h*(100-v)/(100-lo)
    for i in range(lo,101,step):
        txt(69,Y(i),str(i)+'%',15,muted,a='rm')
        line([(86,Y(i)),(1113,Y(i))])
    for i in range(7):
        x=86+1027*i/6
        txt(x,y+h+22,str(i)+' ч',15,muted,a='mm')
        line([(x,y),(x,y+h)],'#E2E8F0')
    for i in range(y,y+h,9):line([(X(best),i),(X(best),i+5)],'#78889E',1.5)
    return Y
def curve(Y,f,c,rr=rows,w=2.5):
    line([(X(a),Y(f(a['val']))) for a in rr],c,w)
    dot(X(best),Y(f(best['val'])),'white',6)
    dot(X(best),Y(f(best['val'])),c,4)
txt(42,43,'Чеканка  /  Шесть часов обучения',32,ink,True)
txt(1113,42,'14 декабря 2026   ·   RTX 5090',17,muted,a='rm')
txt(42,83,'120 проверок на одних и тех же 4 096 стартах   ·   Три камеры, 60 Гц   ·   Проекции с шумом и задержками',18,muted)
txt(42,133,'Доля успешных серий',21,ink,True)
key(326,133,teal,'Десять отскоков')
key(547,133,blue,'Десять отскоков, последние пять на 25–35 см')
Y=axes(178,213,50,10)
curve(Y,lambda v:100*v['ge10']/v['n'],teal)
curve(Y,lambda v:100*v['stable_rate'],blue)
bx=X(best)
txt(bx+12,161,'Лучшие веса  ·  10:24 МСК',16,ink,True)
line([(bx+3,243),(bx+15,289),(bx+24,289)],'#7198DF',1.5)
txt(bx+30,290,'86,4%',20,blue,True)
txt(42,468,'Удержание высоты по коэффициенту восстановления',21,ink,True)
key(654,468,orange,'0,75–0,82')
key(822,468,blue,'0,82–0,90')
key(981,468,purple,'0,90–0,98')
Y=axes(509,190,0,20)
for i,c in enumerate([orange,blue,purple]):
    curve(Y,lambda v:100*v['by_e'][i][2]/v['by_e'][i][1],c,w=2 if i else 2.6)
txt(42,768,'Отдельный тест лучших весов',18,ink,True)
txt(338,768,'1 777 из 2 048  (86,8%)',18,blue,True)
txt(605,768,'С пропусками камер',18,ink,True)
txt(823,768,'1 459 из 2 048  (71,2%)',18,orange,True)
im.save('metrics.png')
im.resize((W,H),Image.Resampling.LANCZOS).save('../../work/ping-metrics-check.png')
