from projection import *
from sorbonne.model import fk,last,cameras
import csv
w=Path('twin_v2/select_v8')
poses=json.load(open(w.parent/'grip49/poses.json'))
with open(w/'results.csv','w') as f,open(w/'impacts.csv','w') as out:
 writer=csv.writer(f);impact=csv.writer(out)
 impact.writerow('grip run hit t_s x_mm y_mm vz_m_s height_cm'.split())
 writer.writerow('grip residual_deg x_mm y_mm height_cm vx_mm_s vy_mm_s vz_mm_s wx wy wz active ideal frames decisions height_ge25'.split()+[k+'_'+v for k in ['wrist','left','right'] for v in ['in_frame','correct','miss','wrong_full','outside_det','median_px','p95_px']]+['triangulated','median_3d_mm','p95_3d_mm','lag_ms'])
 for name,pose in poses.items():
  file=w/(name+'.npz')
  if not file.exists() or not (w/'control'/file.name).exists():continue
  a=np.load(file);b=np.load(w/'control'/file.name)
  assert np.allclose(a['incoming'],b['incoming'])
  for label,s in [('yolo',a),('ideal',b)]:
   for i,r in enumerate(s['hits'][:int(s['n'])+1]):
    impact.writerow([name,label,i,round(r[0],5),*np.round(r[1:3]*1000,2),round(r[6],4),round(s['h'][i-1]*100,2) if i else ''])
  vs=a['vision'][1:];x=a['incoming'];n=int(a['n'])
  row=[name,pose['tilt'],*(x[:2]-[.1,-.98])*1000,(x[2]-.23208)*100,*x[3:6]*1000,*x[6:],n,int(b['n']),len(vs),int(a['decisions']),int(sum(a['h'][:n]>=.25))]
  for j in range(3):
   det=vs[:,5+j*5:10+j*5];uv=[];rad=[]
   for r in vs:
    if not j:CAMS[0]['T']=cameras(last(fk(r[-6:],pose['pre'])))['wrist']
    T=np.array(CAMS[j]['T']);z=(r[1:4]-T[:3,3])@T[:3,2]
    rad.append(.02*np.array(CAMS[j]['K'])[0,0]/max(z,.001))
    uv.append(project(r[1:4],j)[0]-[[92,0],[64,0],[266,0]][j])
   uv=np.array(uv);rad=np.array(rad);detected=det[:,4]>=.25
   margin=np.minimum(uv,(240 if not j else 320)-uv).min(1)
   ok=margin>=rad+1.5
   err=np.linalg.norm(uv-det[:,:2]+.5,axis=1)
   good=ok&detected&(err<=rad)
   row.extend([ok.sum(),good.sum(),(ok&~detected).sum(),(ok&detected&~good).sum(),((margin<-rad)&detected).sum(),*(np.percentile(err[good],[50,95]) if good.any() else ['',''])])
  err=np.linalg.norm(vs[:,21:24]-vs[:,1:4],axis=1)*1000
  row.extend([np.isfinite(err).sum(),*np.nanpercentile(err,[50,95]),np.median(vs[:,4])*1000])
  writer.writerow([round(v,4) if isinstance(v,float) else v for v in row])
