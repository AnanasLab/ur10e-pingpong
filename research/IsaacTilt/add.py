from report import *
pos={}
for r in csv.DictReader(open(p/'positions.csv')):
 key=int(r['id']),float(r['angle_deg'])
 assert key in rows
 pos[key]=[float(r[k]) if r[k] else None for k in ('passive_x_mm','active1_x_mm','active2_x_mm')]
assert len(pos)==len(rows)
extra=['<h2>Как быстро смещается шарик</h2><p>Медианная координата X при трёх первых контактах, в системе пластины. Края алюминия находятся в −75 и +75 мм. Проекция за краем показана, но не засчитывается в серию.</p><div class="scroll"><table><tr><th>Наклон</th><th>Пассивный, мм</th><th>1-й активный, мм</th><th>2-й активный, мм</th></tr>']
for a in angles:
 values=[num(st.median(x for x in v if x is not None)) for v in zip(*(pos[i,a] for i in ids))]
 print(a,values)
 extra.append('<tr><td>'+name(a)+'</td>'+''.join('<td>'+x+'</td>' for x in values)+'</tr>')
extra.append('</table></div>')
html=''.join(s).replace('<h2>Число активных',''.join(extra)+'<h2>Число активных')
assert html.count('class="good"')+html.count('class="fail"')==187
(p/'report.html').write_text(html)
