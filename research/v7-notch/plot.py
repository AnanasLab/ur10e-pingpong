from pathlib import Path
import csv,json
rows=list(csv.DictReader(open("results.csv")))
assert len(rows)>=100
for r in rows:
 for k,v in r.items():r[k]=float(v) if v else None
assert rows[0]['ms'] and any(r['ms']==80 and r['gain']==100 and r['n100']==5959 for r in rows)
Path('index.html').write_text('''<!doctype html><html lang="ru"><meta charset="utf-8"><title>v7 final · Чеканка</title>
<style>body{max-width:1020px;margin:3em auto;font:16px system-ui;color:#203049;background:#f5f7fa}h1{letter-spacing:-1px}svg,section{background:white;border-radius:14px;padding:12px}circle{cursor:pointer;stroke:white;stroke-width:1}circle:hover,circle.selected{stroke:#16263f;stroke-width:3}svg{width:97%}text{fill:#495776;font-size:14px}section{line-height:1.8}select{font:inherit;padding:5px}p{line-height:1.5}small{color:#596782}</style>
<h1>Чеканка и колебания основания</h1>
<p>v7 final · 8192 одинаковые подачи · до 100 активных отскоков · симуляция CUDA</p>
<select id="model"><option value="0">Модель A · демпфирование ∝ gain</option><option value="1">Модель B · демпфирование ∝ √gain</option></select>
<select id="band"><option value="fftM">5–8 Гц</option><option value="near6M">5,5–6,5 Гц</option><option value="near765M">7,25–8 Гц</option></select>
<p>Чем выше и правее, тем лучше. Выбери точку для подробностей. &nbsp; <b style="color:#197a72">● 100%</b> &nbsp; <b style="color:#4259c5">● 80%</b> &nbsp; <b style="color:#b45d24">● 60% gain</b></p>
<svg viewBox="0 0 980 440"></svg><section></section>
<p><small>По горизонтали — снижение RMS момента на основании относительно 80 мс, 100% gain без фильтра. Медиана парных изменений на подачах, где оба варианта достигли сотни. Окно 1–9 с активной игры, FFT с окном Ханна. Пики — 95-й перцентиль максимума за серию по всем подачам. Чистая сотня означает, что все попадания внутри квадрата 13 × 13 см. Для gain ниже 100% и lookahead выше 80 мс отклик привода оценочный. Физическую амплитуду раскачивания стенда модель не измеряет.</small></p>
<script>
let rows='''+json.dumps(rows)+''';
const svg=document.querySelector("svg"),sel=document.querySelector("#model"),band=document.querySelector("#band"),section=document.querySelector("section");
function plot(){
 let data=rows.filter(r=>r.shared>0&&(r.gain==100||r.model==+sel.value)),key=band.value;
 let lo=Math.floor(Math.min(0,...data.map(r=>-r[key]))/10)*10,hi=Math.ceil(Math.max(50,...data.map(r=>-r[key]))/10)*10;
 let x=v=>72+875*(v-lo)/(hi-lo),y=v=>374-342*v/6400,s='';
 for(let j=0;j<=6000;j+=1000)s+='<path stroke="#dbe2eb" d="M72 '+y(j)+'H947"/><text x="18" y="'+(y(j)+5)+'">'+j+'</text>';
 for(let j=lo;j<=hi;j+=10)s+='<text x="'+x(j)+'" y="397" text-anchor="middle">'+j+'%</text>';
 s+='<text x="72" y="18">Серий до 100 отскоков</text><text x="510" y="430" text-anchor="middle">Снижение колебаний момента на основании</text><path stroke="#657390" stroke-dasharray="5 4" fill="none" d="M72 '+y(5735)+'H947 M'+x(50)+' 32 V374"/>';
 svg.innerHTML=s+data.map(r=>'<circle cx="'+x(-r[key])+'" cy="'+y(r.n100)+'" r="6" fill="'+({100:"#197a72",80:"#4259c5",60:"#b45d24"}[r.gain])+'"/>').join('');
 let circles=svg.querySelectorAll("circle");
 circles.forEach((c,i)=>{let r=data[i];c.onclick=c.onmouseenter=()=>{circles.forEach(t=>t.classList.remove('selected'));c.classList.add('selected');
 section.innerHTML='<b>'+r.ms+' мс · gain '+r.gain+'% · '+(r.freq?'notch '+r.freq+' Гц, ширина '+r.width+' Гц':'без фильтра')+'</b><br>Среднее '+r.mean+' · до сотни '+r.n100+' ('+(r.n100/81.92).toFixed(2)+'%) · чистых сотен '+r.clean+'<br>Момент в выбранной полосе '+r[key]+'% · общих сотен '+r.shared+' · пики момента '+r.p95M+'% · пики силы '+r.p95F+'%';}});
 circles[data.findIndex(r=>r.gain==100&&r.ms==80&&r.freq==0)].onclick()
}
sel.onchange=band.onchange=plot;plot()</script></html>''')
