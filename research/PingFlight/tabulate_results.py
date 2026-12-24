"""Tabulate predeclared primary diagnostics. Include failed fits in success counts."""
from score import save,np,csv
labels={'fast':'60 Гц · 848×480', 'square':'60 Гц · 640×480', 'detail':'30 Гц · 1280×800','mixed':'60/30 Гц · 1280×800'}
def table():
    data=[]
    for tag,prefix in [('Исходный',''),('Контраст','contrast_')]:
        with open(prefix+'summary.csv') as f:
            raw=list(csv.DictReader(f))
        for r in raw:
            if r['exposure']=='long' and r['stress']=='0' and r['views']=='all' and r['lead']!='250':
                data.append(dict(detector=tag,**r))
    save('comparison.csv',data)
    with open('results.md','w') as f:
        print('# Прогноз возврата в плоскость ракетки\n',file=f)
        print('Каждое число в таблице показывает, сколько из 24 разных траекторий удалось предсказать с ошибкой по горизонтали меньше 15 мм и по времени меньше 15 мс. Пропуски входят в знаменатель. Условия выбора порога и ограничения описаны в README.md.\n',file=f)
        for tag in ('Исходный','Контраст'):
            print('## '+tag+'\n',file=f)
            print('| Камеры и разрешение D455 | Сброс 12 | 24 | 34 | 45 | Отскок 30 | 45 | 60 |\n|---|---:|---:|---:|---:|---:|---:|---:|',file=f)
            for mode in labels:
                rows=[r for r in data if r['mode']==mode and r['detector']==tag]
                assert len(rows)==7
                print('| '+labels[mode]+' | '+' | '.join(x['within'] for x in rows)+' |',file=f)
            print('\nВысоты в сантиметрах. При сбросе прогноз берётся за 100 мс до пересечения плоскости, при отскоке за 150 мс. Выдержка моделируется усреднением нескольких положений. В режиме 60/30 кисть работает на 60 Гц, боковые на 30 Гц.\n',file=f)
    x=np.loadtxt('racket.csv',skiprows=1,delimiter=',')
    assert len(x)==8224 and len(set(x[:,0]))==48
    print('Racket p50, p95',np.percentile(x[:,3:],[50,95],axis=0))
if __name__=='__main__':table()
