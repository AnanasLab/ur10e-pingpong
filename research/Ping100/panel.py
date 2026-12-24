from pathlib import Path
import json,sys
dest=Path(sys.argv[1])
trials=json.loads(Path('series.json').read_text())
assert len(trials)==100
labels=['0–999']+[f'{i} 000–{i} 999' for i in range(1,10)]+['10 000+']
thresholds=[1,10,100]+list(range(1000,10001,1000))
def norm(v):return f'{v:,}'.replace(',',' ')
def make(surv):
    x='Серии'
    y='Полных подбросов'
    cat=labels if not surv else [norm(t) for t in thresholds]
    def counts(d):
        if surv:return [sum(t['bounces']>=j for t in d) for j in thresholds]
        return [sum(t['bounces']//1000==j for t in d) for j in range(11)]
    allcounts=counts(trials)
    if surv:assert all(x>=y for x,y in zip(allcounts,allcounts[1:]))
    else:assert sum(allcounts)==100
    views=[]
    for name,bands in [('Коэффициент восстановления', [('e < 0,82',.75,.82),('0,82 ≤ e < 0,90',.82,.90),('e ≥ 0,90',.9,1)]),
                       ('Предел ускорения суставов', [('4,5–<5 рад/с²',4.5,5),('5–<5,5 рад/с²',5,5.5),('5,5–6 рад/с²',5.5,6.01)])]:
        key='e_center' if name.startswith('Коэф') else 'acc_rad_s2'
        rows=[]
        for group,lo,hi in bands:
            d=[r for r in trials if lo<=r[key]<hi]
            rows.extend([[lab,group,c] for lab,c in zip(cat,counts(d))])
        assert all(sum(c for l,g,c in rows if l==lab)==n for lab,n in zip(cat,allcounts))
        views.append(dict(label=name,series=name,columns=[y,name,x],rows=rows))
    return dict(id='pong-survival' if surv else 'pong-counts',
        title='Сколько серий из 100 дошли до порога' if surv else 'Сколько серий попало в каждый интервал',
        description='Полные полёты между ударами длительностью от 200 мс. 10 000 — предел наблюдения.',
        height=385 if surv else 335,
        spec=dict(type='horizontalBar',y=y,x=x,xLabel='Серий из 100',showValues=True,sortOrder='original'),
        columns=[y,x],rows=list(map(list,zip(cat,allcounts))),breakdowns=views)
s=Path('panel.in').read_text()
for k,v in [('BARS',make(False)),('REACHED',make(True)),('ROWS',trials)]:
    s=s.replace('@@'+k+'@@',json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',chr(92)+'u003c'))
assert len(s.encode())<1000000 and '@@' not in s
dest.write_text(s)
print(dest,len(dest.read_bytes()))
