exec(open("twin_v2/legacy_fit.py").read().split("rows=[]")[0])
import csv
root=Path("twin_v2")
rows=[]
for d in ds:
 read(d);get()
 if not len(fc):continue
 a=np.load(root/(tag+'.npz'))
 shift={'6126':.056,'6200':.047,'6313':.056,'6352':.059}[tag]
 det[:,1:4]+=shift
 t0,t1=a['records'][:2,1]
 for path in sorted(root.glob('spin-'+tag+'-*.npy')):
  _,_,mu,mode=path.stem.split('-')
  sim=np.load(path)
  err=[]
  for j in [1,2]:
   uv=[];ts=[]
   for r in det:
    tm=r[j+1]
    if tm<t0+.19 or tm>t1-.015:continue
    box=r[4:].reshape(3,5)[j]
    if j==1 and np.linalg.norm(box[:2]-[262,126])<6:continue
    z=view(j,box)
    if z is None:continue
    uv.append(z);ts.append(tm)
   pos=np.stack([np.interp(ts,sim[:,0],sim[:,k]) for k in [1,2,3]],axis=1)
   if len(pos):err.extend(np.linalg.norm(project(pos,j)-uv,axis=1))
  rows.append([int(tag),float(mu),int(mode),np.median(err),len(err)])
with open(root/'pixel_score.csv','w') as f:
 w=csv.writer(f);w.writerow(['run','mu','mode','median_px','n']);w.writerows(rows)
for k in sorted(set((r[1],r[2]) for r in rows)):
 z=[r[3] for r in rows if tuple(r[1:3])==k]
 if len(z)==4:print(k, np.round(z,2),round(np.median(z),2))

