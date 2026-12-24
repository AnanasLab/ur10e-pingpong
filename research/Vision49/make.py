import csv,math,statistics as st
def data(k):return list(csv.DictReader(open(k+'.csv')))
rows=data('results')
hits=data('impacts')
assert len(rows)==len(set(r['grip'] for r in rows))==49
def pct(x,p=.5):
 s=sorted(x)
 return s[round((len(s)-1)*p)]
def num(r,k):return float(r[k])
def total(k):return sum(int(r[k]) for r in rows)
def plot(kind,caption):
 h=[r for r in hits if r['run']==kind and int(r['hit'])]
 assert len(h)==total('active' if kind=='yolo' else 'ideal')
 xy=[(num(r,'x_mm'),num(r,'y_mm')) for r in h]
 d=[math.hypot(*p) for p in xy]
 heights=[num(r,'height_cm') for r in h]
 print(kind,len(h),pct(d),pct(d,.95),max(d),pct(heights),min(heights),max(heights),sum(x>=25 for x in heights))
 dots=''.join(f'<circle cx="{x}" cy="{-y}" r="1.25" fill="#087e79" opacity=".48"><title>{r["grip"]} · {r["hit"]} · {r["height_cm"]} см</title></circle>' for (x,y),r in zip(xy,h))
 return f'<div><h2>{caption}</h2><svg viewBox="-75 -75 150 150"><path d="M-75 0H75 M0 -75V75" stroke="#bccbc8" stroke-width=".4"/><circle r="25" fill="none" stroke="#9eaaa9" stroke-width=".4"/>{dots}</svg><p>До центра, мм · медиана {pct(d):.1f} · P95 {pct(d,.95):.1f}</p></div>'
page="""<!doctype html><meta charset=utf-8><title>Isaac Sim · 49 хватов</title><style>body{font:16px/1.55 system-ui;max-width:980px;margin:3% auto;padding:0 3%;color:#142d37}h1{font-size:clamp(28px,5vw,46px);line-height:1.12}section{display:flex;gap:4%;flex-wrap:wrap}section div{flex:1;min-width:275px}svg{width:98%;border:1px solid #9aafab;background:#f6faf8}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:right;border-bottom:1px solid #dae5e7;padding:5px}th{position:sticky;top:0;background:#e6f4f3}td:first-child,th:first-child{text-align:left}img{width:100%}strong{color:#087e79}</style><strong>ISAAC SIM　 /　 LOOKAHEAD 80 мс</strong>"""
page+=f"<h1>{sum(int(r['active'])==10 for r in rows)} из 49 хватов с YOLO дошли до десяти активных отскоков</h1>"
page+="<p>По одной случайной подаче на сохранённую позу после выравнивания. Пассивный отскок исключён. В парном контроле те же начальные условия и фильтр, координаты шарика на изображении получены проекцией. Остановка после десятого активного отскока ограничивает выводы о длинных сериях.</p><section>"+plot('yolo','YOLO на рендерах')+plot('ideal','Точные проекции')+"</section><p>Каждый квадрат — пластина 150 × 150 мм. Круг радиусом 25 мм. Наведи курсор на точку, чтобы увидеть хват, номер удара и высоту.</p>"
page+="<h2>Что видели камеры</h2><img src='trio.jpg'><p>Кисть, левая, правая. Зелёные окружности показывают ответы YOLO до отсечения краевых рамок.</p><table><tr><th>Камера<th>В кадре<th>Верно<th>Пропуск<th>Смещение &gt; радиуса"
for k,label in zip(('wrist','left','right'),('Кисть','Левая','Правая')):
 a,b,c,d=[total(k+'_'+x) for x in ['in_frame','correct','miss','wrong_full']]
 print(label,a,b,c,d,b/a)
 page+=f'<tr><td>{label}<td>{a}<td>{b/a:.1%}<td>{c}<td>{d}'
page+="</table><p>В знаменателе кадры, где проекция шара целиком в рабочем окне с запасом 1,5 пикселя. Перекрытия не исключались. Верное обнаружение требует уверенности от 0,25 и попадания центра в радиус шарика.</p><h2>Условия</h2><p>PhysX 2 кГц, модель привода 500 Гц, камера и политика около 60 Гц. Три синхронных рендера с общей задержкой по журналу. Коэффициент восстановления 0,88, трение 0,22. Сброс 27–33 см, XY ±15 мм, скорость по горизонтали ±4 см/с на ось, по вертикали ±5 см/с, вращение ±2 рад/с по каждой оси. Остаточный наклон взят из предыдущего теста выравнивания.</p><table><tr><th>Хват<th>Остаток, °<th>Сброс, см<th>YOLO<th>Контроль<th>≥25 см"
for r in rows:
 page+=f"""<tr><td>{r['grip'][2:]}<td>{float(r['residual_deg']):.2f}<td>{float(r['height_cm']):.1f}<td>{r['active']}<td>{r['ideal']}<td>{r['height_ge25']}"""
print(total('frames'),total('triangulated'),total('height_ge25'),st.median(float(r['median_3d_mm']) for r in rows))
open('report.html','w').write(page+'</table>')
