import numpy as np,csv,json
from pathlib import Path
w=np.concatenate([np.genfromtxt(p,delimiter=',',names=True,dtype=None,encoding='utf8',missing_values='',filling_values=np.nan) for p in sorted(Path('.').glob('check?.csv'))+[Path('edge4.csv')]]).view(np.recarray)
def ok(d):return (d.hit>0)&(np.maximum(abs(d.local_x),abs(d.local_y))<.06)&(d.input_fit<.01)&(d.output_fit<.01)&(abs(d.gap)<.020)&(d.dzsim>0)
def report(k,a):
 d=a
 if not len(d):return
 dx=d.dxreal-d.dxsim;dy=d.dyreal-d.dysim;dz=d.dzreal-d.dzsim
 e=np.hypot(dx,dy)*1000
 return [k,len(d),*np.round(np.median([dx,dy,dz],axis=1)*1000,1),*np.round(np.percentile(e,[50,90]),1),round(np.median(abs(dz))*1000,1),round(np.corrcoef(d.dxreal,d.dxsim)[0,1],3),round(np.corrcoef(d.dyreal,d.dysim)[0,1],3),sum(e>150)]
with open('lateral.csv','w') as f:
 out=csv.writer(f);out.writerow(['mode','interior_ok','split']+list(w.dtype.names)[1:])
 for r in w:
  if r.hit==0:continue
  out.writerow([r.mode,int(ok(r)),'fit' if r.tag<4000 else 'test',r.tag,r.hit,*np.round(list(r)[3:],6)])
with open('lateral_summary.csv','w') as f:
 out=csv.writer(f);out.writerow('mode split n bias_x_mm_s bias_y_mm_s bias_z_mm_s p50_xy_mm_s p90_xy_mm_s median_abs_z_mm_s corr_x corr_y over150'.split())
 for m in np.unique(w.mode):
  a=w[(w.mode==m)&(w.hit>0)]
  b=a[ok(a)]
  for label,d in [('fit',b[b.tag<4000]),('test',b[b.tag>4000]),('recent',b[b.tag>5500]),('edge_test',a[(a.tag>4000)&(np.maximum(abs(a.local_x),abs(a.local_y))>=.06)])]:
   if len(d):out.writerow([m,*report(label,d)])
  if m in ['spin','fit']:
   for tag in np.unique(b.tag):
    d=b[b.tag==tag]
    if len(d)>1:out.writerow([m,*report(str(tag),d)])

