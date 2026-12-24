from pathlib import Path
import numpy as np,csv,sys
w=csv.writer(sys.stdout,lineterminator='\n');w.writerow(['id','angle_deg','passive_x_mm','active1_x_mm','active2_x_mm'])
for p in sorted(Path('.').glob('*.npz')):
 d=int(p.stem.split('_')[1])/100
 if d<0:continue
 a=np.load(p)
 w.writerow([int(p.stem[:3]),d,*(a['hits'][:3,1]*1000).round(4)])
 if d==0:
  b=np.load(Path('../pairs100')/(p.stem[:3]+'-80.npz'))
  w.writerow([int(p.stem[:3]),2.784794,*(b['hits'][:3,1]*1000).round(4)])
