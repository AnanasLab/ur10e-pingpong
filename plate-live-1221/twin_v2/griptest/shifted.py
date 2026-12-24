from plate import *
import sorbonne.model as m
from scipy.spatial import ConvexHull
from scipy.optimize import linprog
import numpy as np,json
root=Path(__file__).parent
plate=np.vstack([np.load(f)['v'] for f in (root.parent/'views').glob('*.npz')])*1000
# convex hull disjointness by maximal axis separation with |normal|_1<=1
pieces=[x[ConvexHull(x).vertices] for x in [plate[plate[:,2]>=-10.01],plate[plate[:,2]<-10.01]]]
def clearance(a,b):
 z=np.zeros
 C=np.r_[np.c_[a,-a,np.ones(len(a)),z(len(a))],np.c_[-b,b,-np.ones(len(b)),np.ones(len(b))],[np.r_[np.ones(6),0.,0.]]]
 sol=linprog(np.r_[z(7),-1],A_ub=C,b_ub=np.r_[z(len(a)+len(b)),1.],bounds=[(0,None)]*6+[(None,None)]*2,method='highs')
 return sol.x[-1]
def check(axis,ang):
 R=Rotation.from_rotvec(np.deg2rad(ang)*np.array(dict(X=[1,0,0],Y=[0,1,0],D=[.70710678,.70710678,0],E=[.70710678,-.70710678,0])[axis])).as_matrix()
 n=R[:,0]
 gap=2*(20+32.5*abs(n[1])+13.5*abs(n[2]))/n[0]-.4
 links=ctrl.poses(ctrl.target(Q,gap/1000))
 pivot=np.array([0,51.395,-25.08])
 areas=[];depth=[];mins=[];seps=[]
 for a in m.ARM['attachments']:
  k=a['body']
  if not k.startswith(('left','right')):continue
  t=links[k];p=(t[:3,3]-FACE)*1000
  if k in m.RUBBER_PADS:
   sign=np.sign(p[0]);y,z=np.mgrid[-32.5:32.5:401j,-13.5:13.5:201j].reshape(2,-1)
   grid=p+[0,0,0]+np.stack([y*0-sign*3.75,y,z],axis=1)
   wall=(grid+[0,10,0]-pivot)@R+pivot
   pen=20-sign*wall[:,0];usable=(wall[:,1]>=4)&(wall[:,1]<=78.55)&(wall[:,2]>=-43.08)&(wall[:,2]<=-5.08)
   areas.append(float(np.mean((pen>0)&usable)))
   depth.append(float(np.max(pen[usable])))
   mins.append(float(np.min(np.minimum.reduce([wall[:,1]-4,78.55-wall[:,1],wall[:,2]+43.08,-5.08-wall[:,2]]))))
  else:
   v=(np.array(a['vertices'])@Rotation.from_quat(a['q']).as_matrix().T+a['p'])@t[:3,:3].T*1000+p
   v=(v+[0,10,0]-pivot)@R+pivot
   for pc in pieces:
    if np.max(np.maximum(v.min(0)-pc.max(0),pc.min(0)-v.max(0)))>10: continue
    seps.append(clearance(v,pc))
 return dict(gap=gap,area=min(areas),indent=max(depth),face_margin=min(mins),clear=min(seps+[10]))
data={f'{a}_{i:+}':check(a,i) for a in 'XYDE' for i in range(-6,7)}
(root/'shift.json').write_text(json.dumps(data))
for k,v in data.items():
 if k.endswith(('6','0')):print(k,*np.round(list(v.values()),4))
