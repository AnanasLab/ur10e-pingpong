import csv,math,statistics
from pathlib import Path
def data(f):return list(csv.DictReader(open(f+'.csv')))
rows=data('lateral')
def mm(r,key):return float(r[key])*1000
def panel(mode,title):
 a=[v for v in rows if v['split']=='test' and v['mode']==mode and v['interior_ok']=='1']
 assert len(a)==244
 svg='<svg viewBox="0 0 310 310"><text x="40" y="17">'+title+'</text>'
 for i in [-400,0,400]:
  p=160+i*.21
  svg+=f'<path d="M {p} 32V284 M34 {320-p}H286" stroke="#dce4ef"/><text x="{p}" y="302" text-anchor="middle">{i}</text><text x="30" y="{324-p}" text-anchor="end">{i}</text>'
 svg+='<path d="M34 286L286 34" stroke="#56647c" stroke-dasharray="4 3"/>'
 for v in a:
  x,y=mm(v,'dxreal'),mm(v,'dxsim')
  if abs(x)>600 or abs(y)>600:continue
  special=v['tag']=='5684' and v['hit']=='25'
  svg+=f'<circle cx="{160+x*.21:.2f}" cy="{160-y*.21:.2f}" r="{4 if special else 2.4}" fill="{"#ec602c" if special else "#007885"}" opacity="{1 if special else .58}"><title>{v["tag"]} · {v["hit"]} | {x:.0f} → {y:.0f}</title></circle>'
 return svg+'</svg>'
def table(headers,items):
 return '<table><thead><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in items)+'</tbody></table>'
def chart(series,xmax,ymax,ymin=0):
 svg='<svg viewBox="0 0 740 216">'
 for j in range(5):
  y=180-j*40
  svg+=f'<text x="37" y="{y+4}" text-anchor="end">{ymin+(ymax-ymin)*j/4:g}</text><path d="M45 {y}H720" stroke="#dce4ef"/>'
 for j in range(6):
  svg+=f'<text x="{45+j*135}" y="204" text-anchor="middle">{round(j*xmax/5)}</text>'
 for line,color in series:
  pts=' '.join(f'{45+675*x/xmax:.1f},{180-160*(y-ymin)/(ymax-ymin):.1f}' for x,y in line)
  svg+=f'<polyline points="{pts}" stroke="{color}" fill="none" stroke-width="2.6"/>'
 return svg+'</svg>'
page="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Чеканка · штраф за край</title><style>
body{max-width:900px;margin:36px auto;padding:0 20px;font:16px/1.48 -apple-system,system-ui;color:#17233c;background:#fbfcfe}h1{font-size:30px;line-height:1.1}h2{font-size:21px;margin:36px 0 10px}small{color:#57647a}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #dfe6ef;padding:8px 4px}th:first-child,td:first-child{text-align:left}th{font-size:13px;color:#516079}svg{width:100%;font-size:12px;fill:#45536a}.pair{display:flex;gap:14px}.pair svg{width:48%}article{overflow:auto}b{color:#007885}@media(max-width:600px){.pair{display:block}.pair svg{width:100%}td{font-size:14px}}</style>
<small>ТЕННИСНЫЙ ШАРИК · ПЛАСТИНА 150 × 150 ММ · RTX 5090</small>
<h1>Как штраф за край повлиял на длину серии</h1>
<p>Штраф плавно растёт от 0 до 1 балла, когда большая из двух координат контакта по модулю растёт от 35 до 75 мм. Бонус за центр и ограничения привода сохранены.</p>"""
a=data('independent')
assert len(a)==3 and all(int(v['n'])==8192 for v in a)
names=['Исходные','Лучшие на проверке','Финальные']
page+='<h2>Проверка на 8192 одинаковых стартах</h2><article>'+table(['Веса','Шаг','Среднее','≥10','≥25','≥50','У края, %'],[[n,v['step'],v['mean_capped50'],v['n10'],v['n25'],v['n50'],round(float(v['edge_pct']),2)] for n,v in zip(names,a)])+'</article>'
page+='<p>Доля серий в процентах, дошедших до заданного числа активных отскоков. У края считаем удары в пределах 25 мм от любой стороны. Длина серии ограничена 50. Наблюдения в GPU-среде синтетические, без RGB и аппаратной компенсации +0,8°.</p>'
colors=['#64748b','#007885','#db6b26']
sv=data('survival')
assert len(sv)==50
page+=' · '.join(f'<strong style="color:{c}">{n}</strong>' for c,n in zip(colors,names))
page+=chart([([(0,100)]+[(int(v['n']),100*int(v[m])/8192) for v in sv],c) for m,c in zip(['start','best','final'],colors)],50,100)
page+='<h2>Обучение · 400 контрольных стартов</h2><p>Число серий с десятью отскоками по шагам PPO. <b>Зелёный</b> — любой высоты, оранжевый — все десять не ниже 25 см.</p>'
t=data('training')
page+=chart([([(int(v['update']),int(v[k])) for v in t],c) for k,c in zip(['ten','ten_ge25'],colors[1:])],int(t[-1]['update']),320,80)
page+='<h2>Isaac Sim · боковая скорость после контакта</h2><p>По горизонтали показана оценка по записи, по вертикали — результат Isaac по X в мм/с. Точки ближе к диагонали означают лучшее совпадение. Оранжевым выделен удар №25 серии 5684. Показан диапазон ±600 мм/с.</p><div class="pair">'+panel('spin','Исходная модель')+panel('fit','С поправкой нормали')+'</div>'
page+='<p>PhysX, 2 кГц, восстановленные углы суставов. Шарик заново инициализируется перед каждым ударом по входящей дуге. Вращение переносится из предыдущего расчёта. Поправка нормали −1,20° по X и −0,28° по Y оценена на 69 ударах в семи ранних сериях. Она относится к модели контакта, добавлять её к команде роботу нельзя.</p>'
mapping={'spin':'Исходная','fit':'Поправка нормали','fitSlip':'Поправка, трение 0,025','fitZero':'Поправка, сброс вращения'}
page+=table(['Модель','N','Смещение X','Медиана XY','P90 XY'],[[mapping[r['mode']],r['n'],r['bias_x_mm_s'],r['p50_xy_mm_s'],r['p90_xy_mm_s']] for r in data('lateral_summary') if r['split']=='test' and r['mode'] in mapping])
page+='<p>Ошибки в мм/с на десяти последующих сериях. В таблицу вошли контакты с координатами меньше 60 мм по обеим осям, медианой невязок лучей до 10 мм и ошибкой высоты до 20 мм. Сброс вращения — диагностический опыт. Само вращение камеры не измеряли.</p><h2>Почему важен край</h2><p>Среди 17 контактов вблизи кромки в 6 случаях ошибка XY превысила 500 мм/с. Удаление выступающего бортика в копии модели или сдвиг точки на 5 мм внутрь оставляли по одному такому случаю. Поэтому сначала стоит уточнить профиль бортика и координаты контактов.</p></html>'
Path('report.html').write_text(page)

