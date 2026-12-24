from report import *
from xml.etree import ElementTree as ET
import re
def table(header,records):
 return '<div class="scroll"><table><tr>'+''.join('<th>'+v+'</th>' for v in header)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r)+'</tr>' for r in records)+'</table></div>'
def detail(r):
 x,y,rad,h=zip(*r)
 return [len(h),number(st.median(rad)),number(pct(rad,.95)),number(75-max(max(map(abs,x)),max(map(abs,y)))),number(st.median(h))]
def median(r):
 return number(st.median(r)) if r else '—'
for m in sorted(set(k[0] for k in rows)):
 a=[rows[m,t] for t in tags]
 if not all(a):continue
 b=[]
 for t,r in zip(tags,a):
  x,y,rad,h=zip(*r)
  b.append([t,median(rad[:10]),median(rad[10:50]),median(rad[50:]),number(75-max(max(map(abs,x)),max(map(abs,y)))),sum(v<25 for v in h)])
 print(m, [len(i) for i in a],detail(sum(a,[])),b[-1])
 idx=next(i for i,s in enumerate(out) if s.startswith(f'<section id="m{m}"'))
 out[idx]=out[idx].replace('</section>',table(['Старт','Радиус 1–10','11–50','51–100','Мин. до края','Ниже 25 см'],b)+'</section>')
out.insert(next(i for i,s in enumerate(out) if s.startswith('<section')), '<p>Под графиками указаны медианы расстояния от центра по интервалам отскоков и минимальное расстояние до ближайшего края квадрата в миллиметрах, а также число отскоков ниже 25 см. Все расстояния рассчитаны по проекции центра шарика.</p>')
if (D/'flat.csv').exists():
 flat=defaultdict(list)
 for d in csv.DictReader(open(D/'flat.csv')):
  flat[int(d['ms'])].append(tuple(map(float,(d['x_mm'],d['y_mm'],d['radial_mm'],d['height_cm']))))
 a=[]
 for m in sorted(flat):
  for label,r in [('2,78°',rows[m,'6352']),('0°',flat[m])]: a.append([m,label,*detail(r)])
 print('flat',a)
 out.insert(-1,'<section><h2>Проверка наклона · 6352</h2><p>Пластина повёрнута вокруг её центра до горизонтали в стартовой позе. Координаты центра, начальные условия шарика и веса сохранены. По одному прогону на сочетание параметров. Радиус и расстояние до края указаны в мм.</p>'+table(['мс','Наклон','Отскоков','Радиус P50','Радиус P95','Мин. до края','Высота, см'],a)+'</section>')
html=''.join(out)
for svg in re.findall('<svg.*?</svg>',html): ET.fromstring(svg)
assert html.count('<circle ')==2*sum(map(len,rows.values()))
(D/'report.html').write_text(html)
