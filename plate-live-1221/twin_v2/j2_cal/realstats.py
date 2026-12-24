import csv,numpy as np
from pathlib import Path
w=Path('twin_v2/real_yolo')
r=list(csv.DictReader(open(w/'calibration/test-adapt.csv')))
tests=sorted(i['session'] for i in csv.DictReader(open(w/'split.csv')) if i['group']=='test')
for names in [tests,tests[:11],tests[11:],tests[-3:],tests[-1:]]:
 a=np.array([[float(i[k]) for k in ('old_dx_mm','new_dx_mm','new_dy_mm','new_error_mm')] for i in r if i['session'] in names])
 a=a[np.isfinite(a).all(1)]
 print(names[0],len(names),len(a),np.round(np.median(a,0),2),np.round(np.percentile(a[:,3],95),2),sum(a[:,1]<-40))
