from pathlib import Path
import csv,statistics as st,math
from collections import defaultdict
from html import escape
D=Path(__file__).parent
rows=defaultdict(list)
for d in csv.DictReader(open(D/'contacts.csv')):
 rows[int(d['ms']),d['tag']].append(tuple(map(float,(d['x_mm'],d['y_mm'],d['radial_mm'],d['height_cm']))))
for k,r in rows.items():
 rows[k]=r[:next((i for i,(x,y,_,_) in enumerate(r) if max(abs(x),abs(y))>75),len(r))]
tags=['6126','6200','6313','6352']
colors=['#008978','#ca6414','#5266c5','#a54e8d']
def pct(v,q):
 v=sorted(v); i=(len(v)-1)*q
 return v[math.floor(i)]*(math.ceil(i)-i)+v[math.ceil(i)]*(i-math.floor(i)) if i%1 else v[int(i)]
def number(x):return f'{x:.1f}'.replace('.',',')
def graph(m):
 chunks=['<svg viewBox="0 0 920 255" role="img" aria-label="Высота по отскокам и проекции точек удара">']
 def put(x,y,text):chunks.append(f'<text x="{x}" y="{y}">{text}</text>')
 def line(x,y,u,v,c='#dbe2e4'):chunks.append(f'<path d="M{x} {y}L{u} {v}" stroke="{c}"/>')
 put(45,18,'Высота отскока, см');put(707,18,'Пластина 150 × 150 мм')
 for j in [0,10,20,30,40,50]:
  y=230-4*j;line(45,y,665,y);put(17,y+4,j)
 for i in [1,20,40,60,80,100]:
  x=45+(i-1)*620/99;line(x,30,x,230);put(x-5,249,i)
 chunks.append('<rect x="707" y="30" width="200" height="200" fill="#f3f5f5" stroke="#85969c"/>')
 line(807,30,807,230);line(707,130,907,130)
 for tag,c in zip(tags,colors):
  r=rows[m,tag]
  pts=' '.join(f'{45+i*620/99:.1f},{230-4*h:.1f}' for i,(*_,h) in enumerate(r))
  chunks.append(f'<polyline points="{pts}" fill="none" stroke="{c}" opacity=".8" stroke-width="1.6"/>')
  for i,(x,y,rad,h) in enumerate(r):
   tip=f'<title>{tag} · №{i+1} · {number(h)} см · от центра {number(rad)} мм</title>'
   chunks.append(f'<circle cx="{807+4*x/3:.1f}" cy="{130-4*y/3:.1f}" r="2.6" fill="{c}" fill-opacity=".54">{tip}</circle>')
   chunks.append(f'<circle cx="{45+i*620/99:.1f}" cy="{230-4*h:.1f}" r="{3 if i==len(r)-1 else 2}" fill="{c}" fill-opacity="{1 if i==len(r)-1 else 0}">{tip}</circle>')
 return ''.join(chunks)+'</svg>'
out=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Isaac Sim · 100 отскоков</title><style>body{max-width:980px;margin:40px auto;padding:0 16px;font:16px/1.5 system-ui;color:#172e37;background:#fafbf9}h1{line-height:1.15}p,small{color:#49616a}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:8px;border-bottom:1px solid #dfe6e6}th{font-size:13px}a{color:#006e62}section{margin:28px 0;padding:16px;background:white;border:1px solid #dae2e4;border-radius:12px}svg{width:100%;font-size:13px;fill:#49616a}h2{margin:0 0 8px}b{margin-right:1em}.scroll{overflow:auto}</style>
<small>ISAAC SIM　/　PHYSX 2 кГц　/　ВЕСА 2093</small>
<h1>Стабильность чеканки на длинных сериях</h1>
<p>Четыре старта восстановлены из записей стенда. Для каждого значения lookahead использованы те же старты и начальные состояния генератора шума. Первый пассивный отскок исключён. Считаем серию до первого выхода проекции центра при отскоке за квадрат 150 × 150 мм. При 35 мс по смене знака вертикальной скорости было 7, 6, 7 и 2 отскока, включая события вне пластины. В CSV сохранены все события. На остальных настройках оба подсчёта совпали. 100 означает достижение конца теста. Числа в заголовках — идентификаторы записей.</p>
<div class="scroll"><table><tr><th>мс</th><th>6126</th><th>6200</th><th>6313</th><th>6352</th><th>Высота<br>медиана, см</th><th>Высота<br>P5–P95, см</th><th>От центра<br>P95, мм</th></tr>''']
panels=[]
for m in sorted(set(k[0] for k in rows)):
 if not all((m,t) in rows for t in tags):continue
 rr=[rows[m,t] for t in tags];allr=sum(rr,[])
 h=[v[3] for v in allr];rad=[v[2] for v in allr]
 vals=[f'<a href="#m{m}">{m}</a>',*map(len,rr),number(st.median(h)),number(pct(h,.05))+'–'+number(pct(h,.95)),number(pct(rad,.95))]
 out.append('<tr>'+''.join(f'<td>{x}</td>' for x in vals)+'</tr>')
 panels.append(f'<section id="m{m}"><h2>{m} мс</h2>'+''.join(f'<b style="color:{c}">● {t}</b>' for t,c in zip(tags,colors))+graph(m)+'</section>')
out.append('''</table></div><p>Статистика по всем активным отскокам, поэтому длинные серии имеют больший вес. P5–P95 охватывает центральные 90% значений. Высота отсчитана от положения центра шарика при ударе. Справа показана проекция центра шарика на плоскость пластины в момент отскока. Наведи курсор на точку, чтобы увидеть номер удара.</p>''')
out+=panels
out.append('''<p>Параметры контакта фиксированы, e = 0,88 и μ = 0,22. Три камеры моделируются проекциями, шумом и задержками из журналов. Физика шарика рассчитывается заново. Движение руки задаёт модель приводов, подогнанная по записям для 35 и 80 мс. Промежуточные значения интерполированы, 90 мс — экстраполяция. Четыре старта дают парное сравнение, частоту успеха на стенде по ним оценить нельзя.</p></html>''')
(D/'report.html').write_text(''.join(out))
