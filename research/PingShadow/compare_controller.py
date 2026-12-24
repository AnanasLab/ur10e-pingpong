"""Summarize the offline timing sweep. Approximate vertical ball rebound."""
import numpy as np,json,csv
from pathlib import Path
D=Path(__file__).resolve().parent
data=json.loads((D/'metrics.json').read_text())
rows=json.loads((D/'sorbonne_replay.json').read_text())
with (D/'controller.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('rate_hz tcp_limit_m_s joint_limit_rad_s accel_rad_s2 lag_ms drops median_peak_tcp_m_s median_impact_speed_m_s median_offset_mm max_offset_mm estimated_median_ball_rise_cm'.split())
 for row in rows:
  for lag in (.054,.07,.086):
   v=np.array(row['samples'] if lag==.07 else row['lag_tests'][str(lag)])
   assert v.shape==(5,6) and np.isfinite(v).all()
   h=[]
   for m,(*_,vn,dt) in zip(data,v):
    u=m['second']['before']
    incoming=u+(.001*dt)*(9.81-.12*u*u)
    out=.729*incoming+1.729*vn
    h.append(100*np.log1p(.12*out**2/9.81)/.24)
   w.writerow([row[k] for k in ['hz','tcp','joint','accel']]+[round(1000*lag),5,*np.median(v[:,[0,4,2]],0).round(4),round(v[:,2].max(),2),round(np.median(h),1)])
