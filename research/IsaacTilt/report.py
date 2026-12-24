from pathlib import Path
import math,csv,statistics as st
p=Path(__file__).parent
rows={}
for line in csv.DictReader(open(p/'tilt.csv')):
 r={k:float(v) if v else None for k,v in line.items()}
 assert (r['id'],r['angle_deg']) not in rows
 rows[r['id'],r['angle_deg']]=r
ids=sorted(set(int(k[0]) for k in rows))
angles=sorted(set(k[1] for k in rows))
base=2.784794
assert len(ids)==17 and len(rows)==187
def num(x):return str(round(x,1)).replace('.',',')
def name(x):return ('2,785*' if x==base else f'{x:g}'.replace('.',','))+'°'
def med(r,k):return num(st.median(a[k] for a in r)) if r else '—'
s=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Наклон пластины · Isaac Sim</title>
<style>body{max-width:1080px;margin:4vw auto;padding:0 16px 70px;background:#f7f8f6;color:#122d37;font:16px/1.5 system-ui}h1{line-height:1.12;letter-spacing:-.03em}p,small{color:#465f69}table{width:100%;border-spacing:3px;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px;border-bottom:1px solid #d5dfe2}th{font-size:13px}tr:hover{background:#e8f0ed}.scroll{overflow:auto}section{background:white;border-radius:12px;padding:12px;margin:12px 0}h2{font-size:21px;margin:24px 0 8px}td.good,td.fail{border:0;border-radius:4px;text-align:center;background:#cbece1;color:#075b50}td.fail{background:#ffdfcd;color:#8f3911}td:hover{outline:2px solid #113855}i{background:#198478;display:inline-block;height:11px;border-radius:2px}tr.base i{background:#a56615}.base{background:#fff3dd}.bar{text-align:left;min-width:100px;width:20%}.grid th{text-align:center}.good,.fail{font-size:14px}</style>
<small>ISAAC SIM　/　PHYSX 2 кГц　/　ВЕСА 2093　/　LOOKAHEAD 80 мс</small>
<h1>Как наклон пластины влияет на чеканку</h1>
<p>17 вариаций записи 6352 при каждом угле. Центр пластины и направление наклона сохранены. Для каждого старта совпадают параметры сброса, вращения, контакта и случайного шума камер.</p>
<section><div class="scroll"><table><tr><th>Угол</th><th>До 100</th><th class="bar">Доля серий</th><th>Медиана длины</th><th>Высота, см</th><th>Радиус 95%, мм</th><th>Мин. до края, мм</th></tr>''']
for a in angles:
 R=[rows[i,a] for i in ids];ok=[x for x in R if x['active']==100];n=len(ok)
 print(name(a),n,'failed',[int(x['active']) for x in R if x['active']<100],*[med(ok,k) for k in ['h50_cm','r50_mm','r95_mm','min_edge_mm','spread_mm']])
 s.append(f'<tr class="{"base" if a==base else ""}"><td>{name(a)}</td><td>{n}/17</td><td class="bar"><i style="width:{n/17*100:.3f}%"></i></td><td>{med(R,"active")}</td><td>{med(ok,"h50_cm")}</td><td>{med(ok,"r95_mm")}</td><td>{med(ok,"min_edge_mm")}</td></tr>')
s.append('''</table></div><p>* Исходный угол из реконструкции. Три последних столбца показывают медианы по сериям, дошедшим до 100. Для каждой такой серии отдельно посчитаны медиана высоты, 95-й перцентиль расстояния до центра и минимальное расстояние до края. На больших углах остаются только удачные серии.</p></section>
<h2>Число активных отскоков по каждому старту</h2><p>Зелёный — достигнут предел теста. Оранжевый — серия прервалась. Номер пары совпадает с предыдущим интерактивным отчётом. Наведи курсор на ячейку, чтобы увидеть минимальный запас и высоту.</p>
<div class="scroll"><table class="grid"><tr><th>Пара</th><th>e</th>'''+''.join(f'<th>{name(a)}</th>' for a in angles)+'</tr>')
for i in ids:
 s.append(f'<tr><th>{i+1}</th><th>{rows[i,base]["e"]:.3f}</th>')
 for a in angles:
  r=rows[i,a];n=int(r['active']);c='good' if n==100 else 'fail'
  title=f'Минимум до края {num(r["min_edge_mm"])} мм · высота {num(r["h50_cm"])} см' if n else 'Без попаданий'
  s.append(f'<td class="{c}" title="{title}">{n}</td>')
 s.append('</tr>')
s.append('''</table></div>
<p>Первый пассивный отскок исключён. Считаем активные отскоки до выхода проекции центра шарика при ударе за квадрат 150 × 150 мм, падения или достижения сотни. Модель трёх камер учитывает проекции, шум и задержки из журналов. Положение руки рассчитывается по модели приводов. Результаты относятся к одному направлению наклона и одной реконструкции хвата.</p></html>''')
(p/'report.html').write_text(''.join(s))
