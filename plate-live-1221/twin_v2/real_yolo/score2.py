from truth import *
import sys
mode=sys.argv[1]
labels=['old','old_select','new','new_select'][:(4 if mode in ['lag','final'] else 2)]
manual=list(csv.DictReader(open(left/'manual_eval.csv')))
frames=[];imp=[];tests=[];contacts=[];count=0
for name in sessions:
 b,t,ep,st=read(name);count+=len(b)
 a=np.load(w/(mode+'-eval-'+name+'.npz'));e,ac=a['e'],a['ac'];refs=np.load(w/('ref-'+name+'.npy'))
 assert len(e)==len(refs)
 for r in manual:
  if r['session']!=name:continue
  tm=float(r['left_timestamp']);i=abs(b[:,2]-tm).argmin()
  assert abs(b[i,2]-tm)<1e-5
  xy=np.array([float(r['x']),float(r['y'])])
  tests.append((name,i,xy,ac[i]))
 for r,er in zip(refs,e):
  imp.append((name,r,er))
  z=r[0];i=abs(t[:,1]-z).argmin();dt=t[i,1]-z
  if abs(dt)>.015:continue
  pose=r[1:4]+dt*(r[10:13] if dt<0 else r[13:16])-[0,0,4.905*dt*dt]
  uv=project(pose,1)[0]-[64,0]+.5
  contacts.append((name,i,uv,ac[i]))
 frames.append((ac[:,:,4]>=.25).sum(0))
print('frames',count,np.sum(frames,0),'session files',len(sessions))
print('manual and nearest contact. Total, correct, wrong, missing')
for key,rows in [('manual',tests),('contact',contacts)]:
 box=np.stack([z[3] for z in rows]);uv=np.stack([z[2] for z in rows]);err=np.linalg.norm(box[:,:,:2]-uv[:,None],axis=2)
 seen=box[:,:,4]>=.25;ok=(err<10)&seen
 for sel in [np.ones(len(box),bool),uv[:,1]>=145]:
  print(key,sel.sum(),ok[sel].sum(0),(seen&~ok)[sel].sum(0),(~seen[sel]).sum(0))
 print('detected within 6 and 15px',((err<6)&seen).sum(0),((err<15)&seen).sum(0))
 with open(w/(mode+'-'+key+'.csv'),'w') as f:
  wr=csv.writer(f);wr.writerow(['session','idx','x','y']+labels)
  for i,(name,k,p,v) in enumerate(rows):
   wr.writerow([name,k,*p,*[round(s,3) if vis else 'miss' for s,vis in zip(err[i],seen[i])]])
names=np.array([i[0] for i in imp]);ref=np.stack([i[1] for i in imp]);e=np.stack([i[2] for i in imp])
with open(w/(mode+'-forecast.csv'),'w') as f:
 wr=csv.writer(f);wr.writerow(['session','time_s','reference_x_m','reference_y_m','reference_z_m','plate_gap_mm']+[k+'_'+l for k in labels for l in ['dx_mm','dy_mm','xy_mm','dt_ms','at_contact_mm']])
 for name,r,z in imp:wr.writerow([name,*r[:4],round((r[6]-.02)*1000,3),*np.round(z.ravel(),4)])
print('N, median p90 p95 / timing median p95 / bias xy / misses >20 / same-time median p95')
for j,k in enumerate(labels):
 v=e[:,j]
 print(k,np.isfinite(v[:,2]).sum(),np.nanpercentile(v[:,2],[50,90,95]).round(3),np.nanpercentile(abs(v[:,3]),[50,95]).round(3),np.nanmedian(v[:,:2],axis=0).round(3),sum(v[:,2]>20),np.nanpercentile(v[:,4],[50,95]).round(3))
for j in range(1,len(labels)):
 i=0 if j<3 else 1
 q=e[:,[i,j],2];m=np.isfinite(q).all(1)
 grp=[q[m&(names==s)] for s in np.unique(names) if sum(m&(names==s))]
 rng=np.random.default_rng(1993)
 ci=[]
 for _ in range(2000):
  x=np.vstack([grp[k] for k in rng.integers(len(grp),size=len(grp))])
  ci.append(np.diff(np.percentile(x,[50,95],axis=0),axis=1).ravel())
 print(labels[i],labels[j],m.sum(),len(grp),sum(np.median(u[:,1])<np.median(u[:,0]) for u in grp),'CI',np.percentile(ci,[2.5,97.5],axis=0).round(3))
 print('strict ±3mm height',np.nanpercentile(q[m&(abs(ref[:,6]-.02)<.003)],[50,95],axis=0).round(3))

