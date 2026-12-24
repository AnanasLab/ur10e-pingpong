from pathlib import Path
import numpy as np,json
import csv
g=Path('../policy125/runs/plate150-B1fZC4Ct/plate150-streak-7404270/grip1222')
acc=[]
for f in [g/'steady-snapshot-0-100000.npz',g/'steady-snapshot-16-1000.npz',g/'steady-snapshot-64-1000.npz',g/'steady-snapshot-32-1000.npz',g/'steady-snapshot-48-1000.npz',g/'steady-snapshot-80-1000.npz',*(g/'telemetry_v3').glob('steady-*.npz')]:
 a=np.load(f)
 for idx,(row,nb) in enumerate(zip(a['stats'],a['counts'][0])):
  acc.append([f.parent.name+'/'+f.stem,idx,int(nb),int(row[23]),round(float(row[16]),3),round(float(row[18]),4)])
with open('twin_v2/survival.csv','w') as stream:
 w=csv.writer(stream);w.writerow(['experiment','case','active_apexes','end_1_fall_2_cap_0_unfinished','residual_tilt_deg','tangent_gain']);w.writerows(acc)
print(len(acc),sum(r[3]==0 for r in acc))

