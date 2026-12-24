"""bash localbench stroke_plot.py"""
from observed import root, np, sys, json, frame, blade, cycle
sys.path.append(str(root.parent.parent/'work'/'nanotest'/'pkg'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

navy='#102f45'
blue='#2160bc'
rust='#c24d18'
sea='#007968'
grey='#496479'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'xtick.color':grey,'ytick.color':grey,'axes.labelcolor':grey,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'font.size':10})
fig,axes=plt.subplots(2,1,figsize=(11,7.6),sharex=True)
fig.subplots_adjust(left=.085,right=.963,bottom=.18,top=.81,hspace=.37)
fig.text(.05,.927,'Вертикальное движение центра ракетки',size=20,weight='bold')
fig.text(.05,.874,'UR10e    /    Три подачи с мячом    /    Профиль 80    /    14 декабря 2026',size=11,color=grey)
a,b=axes
a.set_title('Скорость, м/с    ·    Третья подача',loc='left',pad=10,weight='bold')
b.set_title('Ускорение, м/с²    ·    Среднее за 80 мс',loc='left',pad=10,weight='bold')
hits=json.loads((root/'contacts.json').read_text())
runs=sorted((root/'raw').glob('vision.*'),key=lambda p:float((p/'armed.json').read_text()))
for i,(p,h) in enumerate(zip(runs[1:],hits)):
    log=json.loads((p/'motion.json').read_text())['log']
    time=np.array([r['t'] for r in log])
    ms=(time-time[0]-h[1]['t'])*1000
    v=np.array([(blade(frame(r['q']))[2]@np.array(r['dq']))[2] for r in log])
    if i==2:
        goals=np.array([blade(frame(r['goal']))[0][2] for r in log])
        a.step(ms,[(r['command'] or (0,0,0))[2] for r in log],where='post',color=rust,lw=1.6,label='Запрос политики')
        a.plot(ms[1:],np.diff(goals)/.008,color=blue,lw=1.65,label='Цель после ограничений')
        a.plot(ms,v,color=sea,lw=2.6,label='По энкодерам')
        a.scatter([0],[np.interp(0,ms,v)],s=39,color=sea,edgecolor='white',zorder=8)
    b.plot((ms[10:]+ms[:-10])/2,(v[10:]-v[:-10])/.080,lw=1.9,color=[blue,rust,sea][i],label=f'Подача {i+1}')
for ax in axes:
    ax.axvline(0,color=grey,lw=1.15,ls='--')
    ax.axhline(0,color=grey,lw=.7)
    ax.grid(color='#dbe4e9',lw=.8,axis='y')
    ax.set_xlim(-300,350)
    ax.set_axisbelow(True)
    ax.legend(loc='lower right',bbox_to_anchor=(1,1.016),ncol=3,fontsize=9,borderaxespad=0,frameon=False,columnspacing=1.45)
a.set_ylim(-.61,.60)
b.set_ylim(-1.35,1.35)
b.set_xlabel('Время относительно первого активного удара, мс',labelpad=9)
fig.text(.05,.062,'Момент удара оценён по двум камерам с задержкой 70 мс. Поза ракетки в захвате принята номинальной.',size=9.6,color=grey)
fig.text(.05,.035,'Скорость восстановлена по шести суставам с шагом 8 мс. Ускорение рассчитано по изменению скорости за 10 шагов.',size=9.6,color=grey)
fig.savefig(root/'stroke_plot.png',dpi=135)
