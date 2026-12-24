from pathlib import Path
import numpy as np,sys,json,csv
p=Path(__file__).parent
g=json.load(open(p/'offset.json'))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('axis,deg,gap_mm,contact_pct,coarse_deg,photo_deg,sim_deg,oracle_deg,dx_mm,dy_mm,dz_mm,rigid_overlap'.split(','))
for line in (p/'shift.jsonl').read_text().splitlines():
 r=json.loads(line);geo=g[r['name'][2:]]
 w.writerow([r['axis'],r['angle'],round(r['gap'],3),round(geo['area']*100,2),*[round(r[k],5) if k in r else '' for k in ['coarse','photo','sim','exact']],*np.round(r.get('simxyz',[np.nan]*3),4),int(bool(geo['hit']))])
