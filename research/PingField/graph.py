import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,json
from pathlib import Path
cc=json.loads(Path('contacts.json').read_text())
rows={r['label']:r for f in ('profiles','within') for r in json.loads(Path(f+'/results.json').read_text())}
ink='#152e3b';gray='#496271';green='#00796e';blue='#2058ac';orange='#b8562a'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlepad':14,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0})
fig,(a,b)=plt.subplots(1,2,figsize=(13.2,6.25),gridspec_kw=dict(width_ratios=(1,1.1)))
fig.subplots_adjust(top=.74,bottom=.21,left=.07,right=.943,wspace=.42)
fig.text(.045,.91,'Почему шарик теряет высоту',fontsize=21,weight='bold')
fig.text(.045,.843,'UR10e   /   14 декабря 2026      •      Слева — три попытки на стенде. Справа — одна политика на 1 024 одинаковых подачах.',color=gray,fontsize=11)
a.set_title('Стенд   ·   Высота после отскока, см',loc='left')
for i,r in enumerate(cc):
 h=np.array([c['v_out'][2]**2/19.62*100 for c in r])
 a.plot(np.arange(1,len(r)+1),h,marker='o',lw=2.3,label='Подача '+str(i+1),color=[blue,green,orange][i])
a.set_ylim(0,33);a.set_xlim(.85,7.23)
a.axhline(30,ls=(0,(3,4)),color=gray,lw=1)
a.text(6.95,30.7,'Цель 30 см',ha='right',color=gray,fontsize=10)
a.set_xticks(range(1,8));a.set_xlabel('Номер контакта, первый — пассивный',labelpad=8)
a.yaxis.grid(True,alpha=.21);a.set_axisbelow(True)
a.legend(loc='upper right',bbox_to_anchor=(1,.88),frameon=False)
b.set_title('Симуляция   ·   Полных полётов в среднем',loc='left')
names=['stock','acceleration','tcp','v09','mid_acc','v24','v32','v40_hi']
labels=['80  /  3','80  /  6','400  /  3 ¹','90  /  6','160  /  6','240  /  6','320  /  6','400  /  9']
b.set_yticks(range(len(names)),labels)
b.set_xlim(0,10)
b.invert_yaxis()
b.xaxis.grid(True,alpha=.21);b.set_axisbelow(True)
for j,k in enumerate(names):
    r=rows[k];h=r['hits']
    b.barh(j,h,height=.63,color=blue if j==0 else green if j in (1,3) else '#d6a181')
    b.text(h+.13,j,f'{h:.2f}'.replace('.',','),va='center',weight='bold')
b.set_xlabel('Подписи слева — TCP (мм/с) и ускорение суставов (рад/с²)',labelpad=8,fontsize=9.2)
fig.text(.045,.088,'Высота оценена по скорости вылета. Полный полёт длится ≥ 0,20 с. В симуляции e = 0,729. ¹ Изменён только предел TCP.',color=gray,fontsize=9.6)
fig.text(.045,.044,'Оранжевые профили превышали пороги исполнителя. В модели их считали без остановки. На стенде эти скорости не проверялись.',color=gray,fontsize=9.6)
fig.savefig('limits.png',dpi=160)
fig.savefig('preview.png',dpi=78)
