from shifted import *
parts={}
for f in (root.parent/'views').glob('*.npz'):
 a=np.load(f);parts[f.stem]=a['v'][a['f']]*1000
def clip(tri,eq):
 pts=list(tri)
 for n in eq:
  new=[]
  if not pts:return []
  prev=pts[-1];u=prev@n[:3]+n[3]
  for x in pts:
   w=x@n[:3]+n[3]
   if (u<=0)!=(w<=0):new.append(prev+(x-prev)*(u/(u-w)))
   if w<=0:new.append(x)
   prev=x;u=w
  pts=new
 return pts
def intersect(a,i):
 R=Rotation.from_rotvec(np.deg2rad(i)*np.array(dict(X=[1,0,0],Y=[0,1,0],D=[.70710678,.70710678,0],E=[.70710678,-.70710678,0])[a])).as_matrix()
 links=ctrl.poses(ctrl.target(Q,data[f'{a}_{i:+}']['gap']/1000))
 pivot=np.array([0,51.395,-25.08]);hit=set()
 for b in m.ARM['attachments']:
  k=b['body']
  if not k.startswith(('left','right')) or k in m.RUBBER_PADS:continue
  t=links[k];p=(t[:3,3]-FACE)*1000
  v=(np.array(b['vertices'])@Rotation.from_quat(b['q']).as_matrix().T+b['p'])@t[:3,:3].T*1000+p
  v=(v+[0,10,0]-pivot)@R+pivot
  eq=ConvexHull(v).equations
  for name,tr in parts.items():
   mask=((tr.min(1)<=v.max(0))&(tr.max(1)>=v.min(0))).all(1)
   if any(len(clip(x,eq)) for x in tr[mask]):hit.add((k,name))
 return list(hit)
for key in data:
 a,i=key.split('_')
 data[key]['hit']=intersect(a,int(i))
 if data[key]['hit']:print('overlap',key,data[key]['hit'])
(root/'offset.json').write_text(json.dumps(data))
