"""Recompute the report from scored trials."""
import json,sys,csv
from pathlib import Path
import numpy as np
sys.path.append(str(Path('../../work/nanotest/pkg').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
sets=['field','broad','stress','native24','limits']
long_run=(root/'native100.npz').exists()
if long_run:sets.append('native100')
from functools import lru_cache
@lru_cache(None)
def load(run):
    meta=json.loads((root/(run+'.json')).read_text())
    return meta,dict(np.load(root/(run+'.npz')))
def select(run,mode):
    meta,x=load(run)
    i=[p[0] for p in meta['profiles']].index(mode)
    return x['hits'][i,:,0],x['heights'][i,:,1:]*100
rows=[]
for run in sets:
    meta,x=load(run)
    for i,(name,*_) in enumerate(meta['profiles']):
        if name=='check':continue
        c,z=select(run,name)
        n=z.shape[1]
        assert (c<=n).all() and not x['alive'][i].any()
        assert np.all(x['touches'][i,c==n,0]==n+1)
        assert np.all(x['initial'][:,9]==np.float32(.78))
        kept=(c==n)
        allhigh=kept&(abs(z[:,5:]-30)<=5).all(1)
        row=dict(dataset=run,profile=name,n=len(c),cap=n,mean=c.mean(),median=np.median(c),minimum=c.min(),maximum=c.max(),
            reached10=int((c>=10).sum()),reached_cap=kept.sum(),strict10=((c>=10)&(abs(z[:,5:10]-30)<=5).all(1)).sum(),
            all_6_to_cap_in_band=allhigh.sum(),median_z10_cm=np.median(z[c>=10,9]) if (c>=10).any() else '',
            tcp_peak_p95=np.percentile(x['peaks'][i,:,0],95))
        rows.append(row)
        if run=='native24':print(row)
with (root/'summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
assert np.array_equal(load('stress')[1]['initial'][:,:27],load('broad')[1]['initial'][:,:27])
assert np.array_equal(load('field')[1]['heights'][0],load('field')[1]['heights'][-1])
a=load('field')[1];b=load('motion')[1]
assert np.array_equal(a['heights'][:,:,:11],b['heights'])
print('Motion quantiles',np.percentile(b['motion'][6],[50,95],axis=0).round(3))
print('MuJoCo max shift and normal change',np.max(load('native24')[1]['free_grip_max'][3],axis=0))
ink='#132e42'; muted='#466077';blue='#2b56ae';orange='#cb5e21';green='#00776a';grey='#798696'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.top':False,'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':ink,'axes.titlepad':14,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
fig,axs=plt.subplots(1,2,figsize=(12.4,6.6))
fig.subplots_adjust(left=.06,right=.96,top=.737,bottom=.239,wspace=.23)
fig.text(.045,.91,'Чеканка с совместным движением суставов',size=19,weight='bold')
fig.text(.045,.844,'Sorbonne Lab    /    e = 0,78    /    Цель 30 см    /    Три камеры с задержками    /    Без дообучения политики',size=11,color=muted)
left,right=axs
for ax in axs:
    ax.yaxis.grid(True,color='#dfe6ea');ax.set_axisbelow(True)
    ax.set_xlabel('Число полных отскоков',labelpad=9)
left.set_title('Доля серий, дошедших до отскока, %',loc='left')
left.set_xlim(0,100);left.set_ylim(-3,104);left.set_xticks([0,5,10,20,40,60,80,100])
for run,mode,label,color,ls in [('field','stock','Исходный профиль',grey,'-'),('field','raised','Повышенные лимиты',orange,'-'),('field','mix_low','Совместное движение',green,'-'),('stress','mix_low','С разбросом подачи и хвата',blue,'--')]:
    c,z=select(run,mode)
    a=np.arange(0,101)
    left.step(a,100*(c[:,None]>=a[None]).mean(0),where='pre',label=label,color=color,lw=2.4,ls=ls)
left.legend(loc='lower right',bbox_to_anchor=(1,.045),frameon=False,fontsize=9.4)
right.set_title('Высота отскока в MuJoCo, см',loc='left')
right.set_xlim(1,100 if long_run else 25);right.set_ylim(0,45);right.set_xticks([1,10,20,40,60,80,100] if long_run else [1,5,10,15,20,25])
right.axhspan(25,35,color='#d9f3ed',alpha=.8)
right.axhline(30,color=green,lw=1,ls=':')
for mode,color,label in [('stock',grey,'Исходный профиль'),('raised',orange,'Повышенные лимиты'),('mix_low',green,'Совместное движение')]:
    c,z=select('native100' if long_run else 'native24',mode)
    x=np.arange(1,int(c.max())+1)
    lo,med,hi=np.array([np.percentile(z[c>=i,i-1],[10,50,90]) for i in x]).T
    right.fill_between(x,lo,hi,color=color,alpha=.12)
    right.plot(x,med,color=color,lw=2.4,label=label)
right.legend(loc='lower right',bbox_to_anchor=(1,.04),frameon=True,facecolor='white',framealpha=.94,edgecolor='none',fontsize=9.4)
fig.text(.046,.137,'Слева — ускоренная модель, 256 парных подач на каждый режим и 128 сложных подач с ошибкой хвата.',color=muted,fontsize=9.6)
fig.text(.046,.093,'Справа — 24 подачи с подвижной ракеткой. Линии показывают медиану оставшихся серий, полосы — 10–90-й процентили.',color=muted,fontsize=9.6)
fig.text(.046,.049,'Первый контакт исключён. В ускоренной модели e фиксирован, в MuJoCo медиана e равна 0,780 по 40 сбросам.',color=muted,fontsize=9.6)
fig.savefig(root/'result.png',dpi=128)
with open(root/'trials.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['dataset','profile','trial','returns','cap','censored','touches','tilt_deg','offset_mm','speed_xy_mm_s','median_apex_cm_6plus','inside_25_35_6plus','tcp_peak_m_s'])
    for run in sets:
        meta,data=load(run)
        init=data['initial']
        for i,(name,*_) in enumerate(meta['profiles']):
            if name=='check':continue
            cnt,z=select(run,name)
            for k,c in enumerate(cnt.astype(int)):
                hs=z[k,5:c]
                w.writerow([run,name,k+1,c,z.shape[1],int(c==z.shape[1]),int(data['touches'][i,k,0]),init[k,33],1000*np.linalg.norm(init[k,:2]),1000*np.linalg.norm(init[k,3:5]),np.median(hs) if c>=6 else '',int((abs(hs-30)<=5).sum()),data['peaks'][i,k,0]])

