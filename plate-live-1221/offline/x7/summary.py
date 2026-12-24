import numpy as np
from pathlib import Path
import csv
a=np.genfromtxt('comparison.csv',delimiter=',',skip_header=1)
a=a[a[:,2]==150]
with open('series.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['log','n','old_median_mm','new_held_out_median_mm','old_p95_mm','new_held_out_p95_mm','old_gt40','new_held_out_gt40','v7_frozen_median_mm'])
 for id in sorted(set(a[:,0])):
  q=a[a[:,0]==id];errors=abs(q[:,[5,7,8]]-q[:,3,None])*1000
  w.writerow([next(Path('data').glob('real-%d*.npz'%id)).stem,len(q),*np.median(errors[:,:2],0).round(2),*np.percentile(errors[:,:2],95,axis=0).round(2),*(errors[:,:2]>40).sum(0),round(np.median(errors[:,2]),2)])
print('latency',np.percentile(np.concatenate([np.load(f)['lat'] for f in Path('res').glob('*.npz')]),[50,95,99,100]))
print('huge',a[abs(a[:,5]-a[:,3])>.2])
print('all',sum(len(np.load(f)['out'][1:]) for f in Path('data').glob('*.npz')))
