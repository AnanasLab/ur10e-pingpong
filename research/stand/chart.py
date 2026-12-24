"""Diagnostic graph for the stationary 300-frame capture."""
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
s=np.loadtxt(root/'position.csv',delimiter=',',skiprows=1)
d=np.loadtxt(root/'held.csv',delimiter=',',skiprows=1)
t=(d[:,1]-d[0,1])*.001
style={'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#32405b','xtick.color':'#485470','ytick.color':'#485470','text.color':'#152641'}
plt.rcParams.update(style)
fig=plt.figure(figsize=(10.6,6),dpi=150)
a,b=fig.subplots(2,1,sharex=True,gridspec_kw={'height_ratios':[1.45,1]})
fig.subplots_adjust(left=.077,right=.965,top=.805,bottom=.15,hspace=.47)
fig.text(.065,.935,'Мяч в руке над уголком гриппера',size=18,weight='bold')
fig.text(.065,.885,'D405   /   424 × 240   /   59,91 кадра/с   /   300 кадров   /   рука робота неподвижна',size=11,color='#42567a')
for ax in a,b:
    ax.set_xlim(0,5)
    ax.grid(which='major',axis='y',color='#dfe6ef',lw=.8)
    ax.tick_params(length=0,pad=7)
    ax.set_axisbelow(True)
a.set_ylim(0,8)
a.set_yticks(range(0,9,2))
a.set_title('Оценка смещения центра, мм',loc='left',size=12,weight='bold',pad=10)
a.axhline(4,ls='--',color='#8794a2',lw=1.2)
a.plot(t,np.linalg.norm(s[:,:2],axis=1),lw=1.8,color='#265fc9',label='Исходная оценка')
a.plot(t,np.linalg.norm(s[:,8:10],axis=1),lw=1.55,color='#cc5a18',label='С поправкой оптики')
a.legend(loc='lower right',ncol=2,frameon=False,bbox_to_anchor=(1,1.005),borderaxespad=.12)
b.set_title('Совпадения с контуром из 320 точек',loc='left',size=12,weight='bold',pad=10)
b.set_yticks([0,35,70,100,140])
b.set_ylim(0,152)
b.fill_between([0,5],[21,21],[35,35],color='#e4e9f1')
b.plot(t,s[:,2],color='#008276',lw=1.4)
b.axhline(100,ls='--',color='#738298',lw=1.15)
b.text(4.96,86,'Порог видимости 100',color='#4a607d',ha='right',va='center',size=9.4)
b.text(4.96,28,'Пустой фон 21–35',color='#4a607d',ha='right',va='center',size=9.2)
b.set_xlabel('Время, с',labelpad=3)
fig.text(.065,.026,'Обе оценки предполагают радиус 105 мм и контакт в одной точке. Истинное положение центра не измерялось.',size=9.3,color='#44597b')
fig.savefig(root/'held-chart.png')
