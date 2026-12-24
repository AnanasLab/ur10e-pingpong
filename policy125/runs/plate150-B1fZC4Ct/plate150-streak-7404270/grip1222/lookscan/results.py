import numpy as np,csv,sys
from pathlib import Path
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('step,lookahead_ms,model,cases,cap,median_active,ge10,ge100,ge1000,first10_ge25cm,median_first_cm,median_2to10_cm_if_ge10,median_rms_moment_Nm,median_rms_force_N,median_rms_jerk_m_s3'.split(','))
for prefix in ('long','hold'):
 for label,num in [('final',2093),('best',1880),('snapshot',720)]:
  for alt in (0,1):
   for ms in (35,50,60,65,70,75,80,85,90,95,100):
    p=Path(f'{prefix}-{label}-{ms}-{alt}.npz')
    if not p.exists():continue
    a=np.load(p);s,h=a['s'],a['h'];n=s[:,1]
    w.writerow([num,ms,'damping_only' if alt else 'fitted_trend',len(n),1000,np.median(n),*[(n>=k).sum() for k in (10,100,1000)],(h.min(1)>=.25).sum(),round(np.median(h[n>=1,0])*100,2),round(np.median(h[n>=10,1:])*100,2),*np.median(s[:,10:13],axis=0).round(2)])
