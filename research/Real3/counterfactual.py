import csv,math,statistics
rows=list(csv.DictReader(open("passive.csv")))
hits=list(csv.DictReader(open("hits.csv")))
assert len(rows)==19
with open("passive_check.csv","w") as f:
 w=csv.writer(f);w.writerow("run baseline_dx_mm baseline_dy_mm correction_mm modeled_dx_mm".split())
 for r in rows[-3:]:
  a,b=[z for z in hits if int(float(z['run']))==int(r['run'])][:2]
  dt=float(b['time_s'])-float(a['time_s'])
  dx=float(b['ball_x_mm'])-float(a['ball_x_mm']);dy=float(b['ball_y_mm'])-float(a['ball_y_mm'])
  gain=(float(r['vz_out'])-float(r['vz_in']))*math.sin(math.radians(.4))
  correction=1000*gain*dt
  w.writerow([r['run'],round(dx,2),round(dy,2),round(correction,2),round(dx+correction,2)])
