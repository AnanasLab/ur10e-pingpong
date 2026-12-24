import csv,math,statistics as st,base64,json
from pathlib import Path
R=list(csv.DictReader(open('grip.csv')))
assert len(R)==49 and not any(int(r['rigid_overlap']) for r in R)
def num(x):return f'{float(x):.2f}'.replace('.',',') if x!='' else '—'
A={(r['axis'],int(r['deg'])):r for r in R}
def stat(label,rows):
 def vals(k):return [float(r[k]) for r in rows if r[k]]
 c=vals('coarse_deg');s=vals('sim_deg');p=vals('photo_deg')
 print(label,len(rows),len(c),len(p),len(s),[round(x,3) for x in [st.median(c),st.median(s),max(s)]])
 return '<tr>'+''.join('<td>'+str(x)+'</td>' for x in (label,len(rows),len(p),len(s),num(st.median(c)),num(st.median(s)),num(max(s))))+'</tr>'
xyz=[math.sqrt(sum(float(r[k])**2 for k in ('dx_mm','dy_mm','dz_mm'))) for r in R if r['sim_deg']]
print('position',st.median(xyz),max(xyz))
print('fails',[(r['axis'],r['deg'])for r in R if not r['sim_deg']])
h=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Выравнивание ракетки</title>
<style>body{max-width:1020px;margin:4vw auto;padding:0 16px 70px;background:#f8faf9;color:#122d37;font:16px/1.5 system-ui}h1{line-height:1.12;letter-spacing:-.03em}p,small{color:#465f69}table{width:100%;border-spacing:3px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px;border-bottom:1px solid #d5dfe2}th{font-size:13px}th:first-child,td:first-child{text-align:left}tr:hover{background:#e8f0ed}.scroll{overflow:auto}h2{font-size:21px;margin:26px 0 8px}figure{display:grid;grid-template-columns:repeat(3,1fr);margin:8px 0;gap:4px}img{width:100%}td.ok{background:#d3eee7}td.bad{background:#ffe5c7}</style>
<small>ISAAC SIM　/　ТРИ КАМЕРЫ　/　ПЛАСТИНА 150 × 150 ММ</small>
<h1>Выравнивание ракетки в гриппере</h1>
<p>Сборку поворачивали вокруг центра между губками. Рукоятка смещена на 10 мм от кисти вдоль губок по сравнению с номинальной посадкой. Нулевой угол проверен отдельно. Смоделирован жёсткий хват без проскальзывания. Реальные движения и усилия зажима не проверялись.</p>
<h2>Сколько поз прошли обе стадии</h2>
<p>«Фото» — штатные эталоны со стенда. «RTX» — три эталона из той же виртуальной сцены. Для каждого теста входные изображения синтетические. В последней паре столбцов указаны остаточные углы для RTX.</p>
<div class="scroll"><table><tr><th>Ось</th><th>Поз</th><th>Фото</th><th>RTX</th><th>После 1-й, медиана °</th><th>После 2-й, медиана °</th><th>Макс. °</th></tr>''']
for axis,label in zip('XYDE',['Сжатие X','Рукоятка Y','Диагональ X + Y','Диагональ X − Y']):
 h.append(stat(label,[r for r in R if r['axis']==axis and float(r['deg'])]))
h.append(stat('Все, включая 0°',R))
h.append('</table></div><h2>Что видят камеры при повороте вокруг оси сжатия</h2><p>Строки сверху вниз — начальная посадка, после первого движения и после уточнения по синтетическим эталонам. Столбцы — камера на кисти и две боковые камеры.</p>')
for a in [-6,6]:
 r=A['X',a]
 h.append(f'<h3>{a:+}° · остаток после 1-й стадии {num(r["coarse_deg"])}°, после 2-й {num(r["sim_deg"])}°</h3><figure>')
 for j in range(3):
  for i in range(3):
   b=Path(f'{a}_{j}_{i}.jpg').read_bytes()
   assert b[:2]==b'\xff\xd8' and b[-2:]==b'\xff\xd9'
   h.append('<img src="data:image/jpeg;base64,'+base64.b64encode(b).decode()+'">')
 h.append('</figure>')
h.append('''<h2>Результаты по углам</h2><p>Доля контакта — геометрическая оценка площади накладки, соприкасающейся с плоской частью рукоятки при заданном вдавливании до 0,2 мм на сторону. При малой доле контакта неизвестно, удержится ли такой хват. Прочерк означает отсутствие результата.</p>
<div class="scroll"><table><tr><th>Ось</th><th>Задано, °</th><th>Зазор, мм</th><th>Контакт, %</th><th>1-я, °</th><th>2-я фото, °</th><th>2-я RTX, °</th><th>Точная поза, °</th></tr>''')
for (k,i),r in sorted(A.items(),key=lambda x:('XYDE'.index(x[0][0]),x[0][1])):
 h.append(f'<tr><td>{k}</td><td>{i:+}</td>'+''.join(f'<td>{num(r[j])}</td>' for j in ['gap_mm','contact_pct','coarse_deg','photo_deg','sim_deg','oracle_deg'])+'</tr>')
h.append('</table></div><p>D и E обозначают оси X + Y и X − Y соответственно. «Точная поза» показывает ошибку штатного расчёта целевых углов суставов при идеально известном положении крепления.</p></html>')
Path('report.html').write_text(''.join(h))
