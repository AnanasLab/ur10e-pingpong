"""Count first-ten failures and paired counterfactuals in the independent test."""
from pathlib import Path
import json, hashlib, csv
import numpy as np

base=Path('remote')
run=base/'run'
a=base/'audit-grip'
meta=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
events={x['event']:x for x in meta}
best=events['finished']['best_update']
weights=hashlib.sha256((run/'best.npz').read_bytes()).hexdigest()
z=np.load(a/'paired.npz')
assert str(z['sha256'])==weights
initial=z['initial']
g=initial[:,11].astype(int)
tilt=initial[:,6]; twist=initial[:,7]
sh=initial[:,8:11]*1000
r=np.linalg.norm(sh,axis=1)
c=initial[:,:3]*1000
face=np.linalg.norm(c,axis=1)
before=z['prior']; y=z['observed']
n=len(g)
assert n==8192 and int(z['seed'])==910027
fail=y[:,0]<10
F=fail.sum()
height=(y[:,1]<5)&~fail
for event,v in [('initial_test',before),('holdout',y)]:
    row=events[event]['val']
    print(event,'n',n,'ten',sum(v[:,0]>=10),'stable',sum(v[:,1]>=5),row['ge10'],row['stable'])
    for i,(name,num,ten,stable) in enumerate(row['grasp']):
        m=g==i
        assert (int(m.sum()),int((v[m,0]>=10).sum()),int((v[m,1]>=5).sum()))==(num,ten,stable), (event,i,num,ten,stable)
assert np.all((y[:,2]>0)==fail)
def pct(i,n):return ('%.1f'%(100*i/n)).replace('.',',')+'%' if n else '—'
labels=['Без ошибки','Только сдвиг','0–1°','1–2°','2–3°','3–4°','4–5°']
d=['# Ошибки хвата и срывы чеканки','']
def out(s=''):d.append(s)
util=np.genfromtxt(base/'gpu.csv',delimiter=',',skip_header=1,usecols=1)
out(f"RTX 5090, 49 152 параллельные среды. Выполнено {events['finished']['update']} обновления PPO за {events['finished']['elapsed_s']:.1f} с, включая проверки. Медиана загрузки GPU по {len(util)} отсчётам раз в 10 с составила {np.median(util):.0f}%. Выбраны веса обновления {best} по числу стабильных стартов на валидации. Сводка ниже по отдельным 8 192 стартам с seed 910027. Все группы по числу полных возвратов и удержанию высоты сверены с итоговым тестом дообучения. Симулятор использует кинематику руки и упрощённую модель контакта. Трекер получает шумные проекции трёх камер при 60 Гц, без RGB. Удар сбрасывает трекер по событию симулятора.")
out()
out('Срыв означает, что серия не дошла до 10 полных возвратов в пределах 10 секунд. Первое касание открывает счёт. Случаи, когда 10 возвратов есть, но хотя бы один из пиков 6–10 вне 25–35 см, выделены отдельно. При паузе между контактами меньше 200 мс среда также завершает серию.')
out()
out(f'С исходными весами десять возвратов выполнили {int((before[:,0]>=10).sum())}, после — {n-F}. С выполнением условия высоты соответственно {int((before[:,1]==5).sum())} и {n-F-height.sum()}. В контрольном прогоне с дополнительным одновременным отключением трёх камер на 8 из каждых 32 шагов до десяти дошли {events["holdout_stress"]["val"]["ge10"]} из {n}.')
out()
out('В 15% стартов хват номинальный, в 10% есть только сдвиг и в 75% есть сдвиг и поворот. Смещение центра рукоятки выбирается равномерно по объёму шара радиуса 5 мм. Наклон нормали равномерен по углу 0–5° и по азимуту. Поворот вокруг нормали выбирается в оставшемся угловом диапазоне. При плече 129 мм угол меняет также положение центра накладки. Смещение центра накладки и сдвиг рукоятки указаны отдельно. Ошибка хвата фиксируется до конца серии и скрыта от политики.')
out()
out('## Наклон нормали к поверхности')
out()
out('| Условие | Стартов | Срывы до дообучения | Срывы после | Риск срыва после | Доля всех срывов | Только высота после |')
out('|---|---:|---:|---:|---:|---:|---:|')
for i,name in list(enumerate(labels))+[(-1,'Всего')]:
    m=g==i if i>=0 else g>=0
    f=(m&fail).sum()
    out(f'| {name} | {m.sum()} | {(before[m,0]<10).sum()} | {f} | {pct(f,m.sum())} | {pct(f,F)} | {(m&height).sum()} |')
out()
out(f'Из {F} срывов {(fail&(tilt>=2)).sum()} ({pct((fail&(tilt>=2)).sum(),F)}) пришлись на наклон от 2°. В {int((y[:,0]==0).sum())} сериях не завершён даже один полный возврат.')
out()
why={1:'промах мимо рабочей поверхности',2:'короткое повторное касание',4:'ниже нижней границы',8:'выход центра ракетки за 20 см',16:'лимит времени'}
for code,num in zip(*np.unique(y[fail,2].astype(int),return_counts=True)):
    out(f"- {num} — {', '.join(v for k,v in why.items() if k&code)}.")
out()
out('## Наклон и модуль сдвига рукоятки')
out()
out('В каждой ячейке указаны срывы / старты и риск срыва внутри группы. В правом столбце стартов больше из-за равномерного распределения по объёму шара. Левая граница входит в интервал.')
out()
out('| Условие | До 3 мм | 3–4 мм | 4–5 мм |')
out('|---|---:|---:|---:|')
def cell(mask):
    f=(mask&fail).sum()
    return f'{f}/{mask.sum()} ({pct(f,mask.sum())})' if mask.any() else '—'
for i,name in enumerate(labels[1:],1):
    out('| '+name+' | '+' | '.join(cell((g==i)&(r>=lo)&(r<hi)) for lo,hi in [(0,3),(3,4),(4,5.001)])+' |')
out()
out('## Чувствительность к малым наклонам')
out()
out('Даны 95%-е интервалы Уилсона для вероятности срыва при независимых случайных стартах из данной модели. Они не учитывают расхождение с реальной установкой.')
out()
out('| Наклон | Срывы / старты | 95%-й интервал | Срывы без сдвига |')
out('|---|---:|---:|---:|')
for lo in np.arange(0.,3.5,.5):
    m=(g>=2)&(tilt>=lo)&(tilt<lo+.5)
    k=m.sum()
    rate=fail[m].mean()
    w=1.959964
    mid=(rate+w**2/(2*k))/(1+w**2/k)
    half=w*np.sqrt(rate*(1-rate)/k+w**2/(4*k*k))/(1+w**2/k)
    label=('%g–%g°'%(lo,lo+.5)).replace('.',',')
    out(f'| {label} | {cell(m)} | {pct(max(0,mid-half),1)} – {pct(min(1,mid+half),1)} | {(z["no_shift"][m,0]<10).sum()}/{k} |')
out()
out('## Повтор тех же стартов с одной исправленной составляющей хвата')
out()
out('На каждом повторе остались те же веса, параметры мяча и контакта, состояние руки, поток случайных чисел и задержки. При коррекции поворота пересчитывается и центр накладки. Успех здесь означает 10 возвратов независимо от высоты. Кадры могут попадать в поле зрения иначе при изменении траектории.')
out()
out('| Изменение | Срывов | Риск | Исправлено из исходных срывов | Новых срывов | Успех с высотой |')
out('|---|---:|---:|---:|---:|---:|')
for key,name in [('observed','Исходный хват'),('no_shift','Убран сдвиг рукоятки'),('no_tilt','Убран наклон нормали'),('no_twist','Убран разворот вокруг нормали')]:
    f=z[key][:,0]<10
    out(f'| {name} | {f.sum()} | {pct(f.sum(),n)} | {(fail&~f).sum()} | {(~fail&f).sum()} | {(z[key][:,1]==5).sum()} |')
out()
iso=np.load(a/'isolate.npz')
assert np.array_equal(iso['initial'],initial) and np.array_equal(y,iso['observed'])
out('## Если менять наклон и центр накладки независимо')
out()
out('Второй контроль разделяет влияние самого наклона и смещения центра накладки при повороте относительно ручки. Независимо задаются центр и нормаль в системе ракетки. Это диагностическая подмена геометрии внутри симулятора. Исходные результаты всех стартов полностью воспроизвелись.')
out()
out('| Что меняется | Срывы / старты | Успешны по высоте и числу возвратов |')
out('|---|---:|---:|')
for key,label in [('observed','Без изменений'),('only_flat','Выровнена нормаль, центр сохранён'),('only_center','Возвращён номинальный центр, наклон сохранён')]:
    count=(iso[key][:,0]<10).sum()
    out(f'| {label} | {count}/{n} ({pct(count,n)}) | {(iso[key][:,1]==5).sum()} |')
out()
out('## Направление ошибки и положение центра')
out()
out('Ось u направлена поперёк ракетки, v — от рукоятки к накладке, n — по нормали к рабочей поверхности. Сектор наклона определяется по наибольшей проекции нормали. Для сдвига рукоятки отдельно выбраны попытки без поворота. Величина полного смещения центра накладки включает вклад угла и не изолирует перенос рукоятки.')
out()
out('| Группа | Срывы / старты |')
out('|---|---:|')
for i,l in enumerate('uvn'):
    for s in (-1,1):
        out('| Только сдвиг, '+('+' if s>0 else '−')+l+' | '+cell((g==1)&(s*sh[:,i]>0))+' |')
for i,l in enumerate('uv'):
    for s in (-1,1):
        m=(np.argmax(abs(initial[:,3:5]),axis=1)==i)&(s*initial[:,3+i]>0)
        out('| Наклон 1–2° в сторону '+('+' if s>0 else '−')+l+' | '+cell((g==3)&m)+' |')
for lo,hi in [(0,3),(3,6),(6,9),(9,12),(12,18)]:
    out(f'| Центр накладки {lo}–{hi} мм, все старты | '+cell((face>=lo)&(face<hi))+' |')
out()
out('Каждый сдвиг входит в строки по всем трём осям, поэтому их суммировать нельзя. Группы по направлению наклона не пересекаются.')
out()
out('## Отдельная минутная проверка')
out()
t0=np.load(base/'duration'/'initial-minute.npz')
t1=np.load(a/'final-minute.npz')
assert np.array_equal(t0['initial'],t1['initial'])
assert json.loads((a/'final-minute.json').read_text())['hash']==weights
out('2 048 других стартов с seed 394779. Сравнение до и после на совпадающих начальных условиях без ограничения в 10 возвратов. В таблице число продолжающихся серий. Условия физического срыва те же, что в обучении. Высота не используется как условие завершения.')
out()
out('| Условие | Попытки | До, 10 с | До, 60 с | После, 10 с | После, 30 с | После, 60 с |')
out('|---|---:|---:|---:|---:|---:|---:|')
for i,label in list(enumerate(labels))+[(-1,'Всего')]:
    m=t0['initial'][:,11]==i if i>=0 else t0['initial'][:,11]>=0
    out('| '+label+' | '+str(m.sum())+' | '+' | '.join(str(int(h['history'][j,m,0].sum())) for h,j in [(t0,0),(t0,2),(t1,0),(t1,1),(t1,2)])+' |')
out()
out('Это проверка дообученной модели. Отдельные причинные выводы о пользе длинных обучающих эпизодов потребовали бы двух обучений с одинаковым бюджетом. Длинный опыт на 100 стартов без ошибки хвата использовал предыдущие веса и другие правила завершения.')
out()
out('В CSV код 0 обозначает успех по десяти возвратам. Остальные коды складываются из битов 1 (промах), 2 (короткий контакт), 4 (падение за границу), 8 (выход за горизонтальный предел), 16 (лимит времени). Координаты сдвигов и углы указаны для начала эпизода, end_s — время регистрации исхода с шагом 16 мс. Столбец only_height_fail выделяет 10 состоявшихся возвратов с отклонением по высоте.')
out()
out(f'Веса SHA-256 {weights}. Данные [всех попыток](grip.csv) и [только срывов](failures.csv). Код [проверки](audit.py), [разделения факторов](isolate.py) и [отчёта](report.py).')
Path('README.md').write_text('\n'.join(d)+'\n')
for filename,keep in [('grip.csv',g>=0),('failures.csv',fail)]:
    with open(filename,'w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow('id group tilt_deg twist_deg normal_u normal_v normal_n du_mm dv_mm dn_mm shift_mm face_u_mm face_v_mm face_n_mm face_mm ball_x_mm ball_y_mm ball_z_mm vx_mm_s vy_mm_s vz_mm_s e mu command_ms accel_rad_s2 returns_before returns_after only_height_fail failure_code end_s returns_no_shift returns_no_tilt returns_no_twist returns_flat_same_center returns_centered_same_tilt'.split())
        for i in np.where(keep)[0]:
            w.writerow([i+1,labels[g[i]],*[round(float(k),7) for k in [tilt[i],twist[i],*initial[i,3:6],*sh[i],r[i],*c[i],face[i],*list(1000*initial[i,30:36]),initial[i,12],initial[i,14],initial[i,17]*1000,initial[i,-1]]],int(before[i,0]),int(y[i,0]),int(height[i]),int(y[i,2]),round(float(y[i,3])*.016,3),*[int(z[key][i,0]) for key in ('no_shift','no_tilt','no_twist')],int(iso['only_flat'][i,0]),int(iso['only_center'][i,0])])
    assert len(list(csv.reader(open(filename))))==1+keep.sum()
print('\n'.join(d))

