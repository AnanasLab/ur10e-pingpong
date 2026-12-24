from pathlib import Path
import numpy as np,sys,json,csv
poses=json.load(open('poses.json'))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('axis initial_deg residual_deg dx_mm dy_mm dz_mm pad_geom_percent active observations decisions impact time_s x_mm y_mm height_cm'.split())
ref=None
for name,item in poses.items():
 p=Path(name+'.npz')
 if not p.exists():continue
 a=np.load(p)
 if ref is None:ref=a['incoming']
 assert np.array_equal(a['incoming'],ref)
 n=int(a['n']);hits=a['hits'];h=a['h']
 assert n<=10 and len(hits)>=n+1 and len(h)>=n and a['decisions']>0
 assert np.max(abs(hits[:n+1,1:3]))<=.075 and np.all(h[:n]>0)
 for j in range(1,n+1):
  w.writerow([name[2],int(name[4:]),round(item['tilt'],5),*np.round(item['delta'],4),round(100*item['area'],3),n,int(a['obs']),int(a['decisions']),j,round(hits[j,0],4),*np.round(1000*hits[j,1:3],3),round(h[j-1]*100,3)])
