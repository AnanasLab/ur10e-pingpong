import csv,json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
with open('trajectories.csv') as f: rows=list(csv.reader(f))[1:]
x=np.array([r[1:] for r in rows if '002-trial-2' in r[0]],float)
plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#314554','text.color':'#192E3A','xtick.color':'#445B67','ytick.color':'#445B67'})
fig,ax=plt.subplots(1,2,figsize=(13.6,5.25),gridspec_kw={'width_ratios':[1.15,1]})
fig.subplots_adjust(left=.069,right=.98,top=.733,bottom=.177,wspace=.19)
fig.text(.034,.919,'Скорость ракетки и длина серии',fontsize=20,weight='bold')
fig.text(.035,.849,'UR10e    /    14 декабря 2026     •     Слева — взмах без шарика на стенде. Справа — симуляция с моделью привода.',fontsize=11)
for a in ax:
    a.tick_params(length=0,pad=8)
    a.grid(axis='y',color='#dce4e7')
    a.set_axisbelow(True)
a=ax[0]
a.set_title('Вертикальная скорость, мм/с  ·  запись № 2',loc='left',weight='bold',pad=13)
a.axvline(0,ls=':',color='#384e56')
a.text(-6,-84,'Расчётный удар',ha='right',fontsize=9)
for j,c,l,style in [(4,'#ad7925','Задержка 72 мс','--'),(3,'#059584','После калибровки','-'),(1,'#253e85','Стенд','-')]:
    a.plot(x[:,0],x[:,j],label=l,color=c,lw=2.1 if j!=3 else 3.6,alpha=.84 if j==3 else 1,ls=style)
a.legend(loc='upper left',frameon=False,fontsize=9)
a.set_xlim(-359,156); a.set_ylim(-94,97)
a.set_xlabel('Время относительно расчётного удара, мс',labelpad=9)
a=ax[1]
a.set_title('Среднее число полных полётов  ·  симуляция',loc='left',weight='bold',pad=13)
d=[json.loads(l) for l in open('sim/measured.log') if 'variant' in l]
for mode,c,name,marker in [('passive','#93a2ac','Без движения','s'),('prior','#ad7925','Прежняя политика','o'),('tuned','#059584','Новая политика','o')]:
    xy=sorted((r['e'],r['mean']) for r in d if r['variant']==mode)
    a.plot(*zip(*xy),color=c,label=name,marker=marker,ms=6,lw=2)
a.set_xticks([r['e'] for r in d[:5]],[('%.3f'%r['e']).replace('.',',') for r in d[:5]],rotation=30,fontsize=9)
a.set_ylim(0,7);a.set_xlabel('Коэффициент восстановления',labelpad=5)
a.legend(loc='upper left',frameon=False,fontsize=9)
fig.savefig('dynamics.png',dpi=150)
fig.savefig('thumb.png',dpi=76)
