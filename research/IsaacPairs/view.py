from stats import *
p100=full(pairs,100)
def f(x):
 return f'{x:.2f}'.replace('.',',')
def table(head,body):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in r)+'</tr>' for r in body)+'</tbody></table></div>'
def both(p):
 return [sum(r[j]['n']==100 for r in p) for j in (0,1)]
points=json.load(open(root/'points.json'))
data=[]
for a,b in pairs:
 i=int(a['pair']);r=[points[f'{i}-{m}'] for m in (80,90)]
 assert len(r[0])==a['n']*3 and len(r[1])==b['n']*3
 data.append([i,int(a['tag']),round(a['e'],3),round(a['mu'],3),r])
h=['''<!doctype html><html lang="ru"><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><title>Isaac Sim · 80 и 90 мс</title>
<style>body{margin:4vw auto;max-width:980px;padding:0 16px 70px;background:#f7f8f6;color:#122d37;font:16px/1.5 system-ui}h1{line-height:1.12;letter-spacing:-.03em}p,small{color:#465f69}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:right;border-bottom:1px solid #d5dfe2;padding:8px}th:first-child,td:first-child{text-align:left}th{font-size:13px}tr:hover{background:#e8f0ed}.scroll{overflow:auto}section{background:white;border-radius:12px;padding:16px;margin:12px 0}button,select{font:inherit;border:1px solid #c0d0d5;background:white;padding:6px;border-radius:5px;margin:4px}svg{width:100%;font-size:14px;fill:#253f48}h2{font-size:21px;margin:24px 0 8px}#summary{font-variant-numeric:tabular-nums}.a{color:#1677b4}.b{color:#ce542c}label{white-space:nowrap}</style>
<small>ISAAC SIM　/　PHYSX 2 кГц　/　ШАГ 2093</small>
<h1>Сравнение lookahead на парных стартах</h1>''']
h.append(f'<p>По {len(pairs)} стартов для каждой настройки. Первый пассивный отскок исключён. Внутри пары совпадают начальные условия и последовательность случайных чисел для камер.</p>')
h.append(table(['Серии','80 мс','90 мс','Только 80','Только 90'],[[f'≥ {n} отскоков',sum(a['n']>=n for a,b in pairs),sum(b['n']>=n for a,b in pairs),sum(a['n']>=n>b['n'] for a,b in pairs),sum(b['n']>=n>a['n'] for a,b in pairs)]for n in [1,5,10,25,50,100]]))
h.append(f'<h2>Кучность и попадание в центр</h2><p>Сравниваем {len(p100)} пар, дошедших до 100 при обеих настройках. Кучность оцениваем по RMS расстояния до средней точки конкретной серии. Смещение — расстояние от этой точки до центра пластины. По каждому столбцу показана медиана.</p>')
body=[]
for label,k in [('Разброс, мм','spread_mm'),('Смещение, мм','bias_mm'),('Радиус 95% ударов, мм','r95_mm'),('Мин. запас до края, мм','min_edge_mm'),('Высота, см','h_med_cm')]:
 a,b,d,l,u,n1,n2=stat(p100,k)
 body.append([label,f(a),f(b),f(d),f'{f(l)} … {f(u)}',n1])
h.append(table(['Метрика','80 мс','90 мс','Δ в паре','95% интервал Δ','90 < 80, пар'],body))
h.append('<p>Δ — медиана разностей 90 − 80 мс, интервал получен бутстрэпом по парам (5 000 повторов). Учитывает разброс стартов внутри модели. Четыре исходные записи ограничивают переносимость оценки на стенд.</p>')
h.append('<p>В 28 из 54 полных пар разброс за всю сотню меньше при 90 мс, в 26 — при 80 мс. По первым десяти отскокам преимущество 90 мс заметнее — 38 из 54 пар.</p><h2>Различия по исходным записям</h2>')
h.append(table(['Запись','Пар','100 при 80','100 при 90','Обе до 100','Разброс меньше при 90'],[[t,len(p),*both(p),len(full(p,100)),sum(a['spread_mm']>b['spread_mm'] for a,b in full(p,100))] for t in (6126,6200,6313,6352)for p in [[(a,b) for a,b in pairs if a['tag']==t]]]))
h.append('''<h2>Точки ударов каждой пары</h2>
<section><button id="prev">←</button><select id="sel"></select><button id="next">→</button> <label><input id="center" type="checkbox"> Совместить средние точки</label><p id="meta"></p><svg viewBox="0 0 820 443" id="svg"></svg>
<small>Метка + показывает среднюю точку. В режиме совмещения начало координат переносится в среднюю точку каждой серии. Наведи курсор на удар для просмотра высоты и координат в исходной системе пластины.</small></section>
<h2>Условия</h2><p>68 завершённых пар из 100 запланированных, на основе четырёх записей. Остановлено досрочно. Один непарный прогон исключён. Добавлено равномерное возмущение положения шарика в XY ±15 мм, по Z ±30 мм, скорости ±0,04 и ±0,05 м/с соответственно, вращения ±2 рад/с по каждой оси. Заданные коэффициенты восстановления 0,83–0,90, трения 0,154–0,286. Три камеры моделируются проекциями, шумом 0,35 пикселя и задержками из журналов. Детектор на RGB не запускался. Отклик 80 мс основан на телеметрии, 90 мс — экстраполяция. Стоп по выходу проекции центра при отскоке за квадрат 150 × 150 мм, падению или достижению 100 активных отскоков.</p>
<script>const data='''+json.dumps(data,separators=(',',':'))+''';
const $=id=>document.getElementById(id),s=$('sel');
data.forEach(([i,t,e,m,r],j)=>s.add(new Option('Пара '+(i+1)+' · '+r.map(x=>x.length/3).join(' / '),j)));
function draw(){
const [i,t,e,m,r]=data[s.selectedIndex],c=$('center').checked;
$('meta').textContent='Запись '+t+' · e = '+e+' · μ = '+m+' · квадрат 150 × 150 мм';
let g='';
r.forEach((v,j)=>{
 const X=210+j*400,Y=215,C=j?'#ce542c':'#1677b4',n=v.length/3;
 let a=0,b=0,z=0;
 for(let k=0;k<v.length;k+=3){a+=v[k]/n;b+=v[k+1]/n;z+=(v[k]**2+v[k+1]**2)/n}
 let x=X-(c?2.3*a:0),y=Y+(c?2.3*b:0);
 g+='<text x="'+X+'" text-anchor="middle" y="24" fill="'+C+'" font-weight="bold">'+(80+j*10)+' мс · '+n+' отск.</text>';
 if(!c)g+='<rect x="'+(X-172.5)+'" y="42.5" width="345" height="345" fill="#fafbfb" stroke="#90a5ad"/>';
 g+='<path d="M'+(X-172)+' 215h344 M'+X+' 43v344" stroke="#b6c8ce"/>';
 for(let k=0;k<v.length;k+=3)g+='<circle cx="'+(x+2.3*v[k])+'" cy="'+(y-2.3*v[k+1])+'" r="4" fill="'+C+'" opacity=".65"><title>№'+(k/3+1)+' · '+v[k]+', '+v[k+1]+' мм · '+v[k+2]+' см</title></circle>';
 if(n)g+='<path stroke="#162d36" stroke-width="2.5" d="M'+(x+2.3*a-8)+' '+(y-2.3*b)+'h16 m-8 -8v16"/><text x="'+X+'" y="418" text-anchor="middle">Разброс '+Math.sqrt(Math.max(0,z-a*a-b*b)).toFixed(1)+' мм · смещение '+Math.hypot(a,b).toFixed(1)+' мм</text>';
});$('svg').innerHTML=g}
$('prev').onclick=()=>{s.selectedIndex=(s.selectedIndex+data.length-1)%data.length;draw()};
$('next').onclick=()=>{s.selectedIndex=(s.selectedIndex+1)%data.length;draw()};
s.onchange=$('center').onchange=draw;draw()</script></html>''')
(root/'report.html').write_text(''.join(h))
