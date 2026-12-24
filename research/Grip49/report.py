import csv,math,statistics as st
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
p=Path(__file__).parent
rows=defaultdict(list)
for row in csv.DictReader(open(p/'hits.csv')):
 rows[row.pop('axis'),int(row.pop('initial_deg'))].append({k:float(v) for k,v in row.items()})
assert len(rows)==49
for k,v in rows.items():
 assert len(v)==v[0]['active'] and [d['impact'] for d in v]==list(range(1,1+len(v)))
def edge(d):return 75-max(abs(d['x_mm']),abs(d['y_mm']))
def num(x):return f'{x:.1f}'.replace('.',',')
allhits=sum(rows.values(),[]);good=sum(len(v)==10 for v in rows.values())
print('N',len(allhits),good,'>=25',sum(x['height_cm']>=25 for x in allhits))
for vals in [[x['height_cm']for x in allhits],[x['height_cm']for x in allhits if x['impact']==1],[x['height_cm']for x in allhits if x['impact']>=5],[edge(d)for d in allhits],[math.hypot(d['x_mm'],d['y_mm'])for d in allhits]]:
 print(min(vals),st.median(vals),max(vals))
for key,v in rows.items():
 if min(map(edge,v))==min(map(edge,allhits)) or len(v)<10:print(key,min(v,key=edge))
out=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Чеканка после выравнивания</title><style>body{margin:4vw auto;max-width:980px;padding:0 16px 70px;background:#fafbf9;color:#122d37;font:16px/1.5 system-ui}h1{line-height:1.12}p,small{color:#465f69}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px;border-bottom:1px solid #d5dfe2}th{font-size:13px}tr:hover{background:#e8f0ed}.scroll{overflow:auto}svg{width:100%;font-size:14px;fill:#253f48}h2{font-size:21px;margin:24px 0 8px}</style>
<small>ISAAC SIM　/　PHYSX 2 кГц　/　ШАГ 2093　/　LOOKAHEAD 80 мс</small>
<h1>Чеканка после выравнивания ракетки</h1>''',f'<p>До 10 активных отскоков дошли {good} из 49 хватов. Во всех сериях одна подача по записи 6352, e = 0,88, μ = 0,22. Первый пассивный отскок исключён.</p>']
s=['<svg viewBox="0 0 940 350"><text x="45" y="21">Высота активного отскока, см</text><text x="626" y="21">Пластина 150 × 150 мм</text><rect x="626" y="40" width="270" height="270" fill="white" stroke="#688088"/><path d="M761 40v270 M626 175h270" stroke="#cdd8dd"/>']
for y in [20,25,30,35,40]:
 j=310-(y-20)*12
 s.append(f'<path d="M50 {j}H550" stroke="#cdd8dd"/><text x="16" y="{j+5}">{y}</text>')
for i in range(10):s.append(f'<text x="{52+54*i}" y="334">{i+1}</text>')
for (a,i),v in rows.items():
 pts=" ".join(f"{56+54*j},{310-(d['height_cm']-20)*12:.1f}" for j,d in enumerate(v))
 s.append(f'<polyline points="{pts}" stroke="#047969" stroke-opacity=".23" fill="none"/>')
 for j,d in enumerate(v):
  x=761+d['x_mm']*1.8;y=175-d['y_mm']*1.8
  col='#cc551a' if j==0 else '#007e72'
  s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{col}" fill-opacity=".52"><title>{a} {i:+}°, удар №{j+1}, до края {num(edge(d))} мм</title></circle>')
s.append('</svg>');ET.fromstring(''.join(s));out+=s
out.append('''<p>Каждая линия — один хват. Справа показаны проекции центра шарика при контакте. Оранжевый — первый активный удар, зелёный — последующие.</p>
<h2>Все 49 стартов</h2><p>X — ось сжатия губок, Y — вдоль рукоятки, D и E — две диагонали. Запас до края — минимальное расстояние от проекции центра шарика до ближайшего края пластины.</p>
<div class="scroll"><table><tr><th>Ось</th><th>Угол до, °</th><th>После, °</th><th>Отскоков</th><th>Медиана высоты, см</th><th>Мин. до края, мм</th></tr>''')
for (a,i),v in sorted(rows.items(),key=lambda x:('XYDE'.index(x[0][0]),x[0][1])):
 out.append(f'<tr><td>{a}</td><td>{i:+}</td><td>{v[0]["residual_deg"]:.3f}</td><td>{len(v)}</td><td>{num(st.median(d["height_cm"] for d in v))}</td><td>{num(min(map(edge,v)))}</td></tr>')
out.append('</table></div><p>Использованы сохранённые позы после двух стадий выравнивания с эталонами RTX. Глубина посадки, раскрытие и смещение центра сохранены. Хват жёсткий, проскальзывание не моделировалось. Политика получает наблюдения из проекций трёх камер с шумом, границами кадра и задержками. Детектор RGB во время полёта не запускался.</p></html>')
(p/'report.html').write_text(''.join(out))
