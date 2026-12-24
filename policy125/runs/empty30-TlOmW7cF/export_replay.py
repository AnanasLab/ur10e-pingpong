"""Visual replay export of the unmodified URSim logs. Run with bash lab export_replay.py."""
from pathlib import Path
import zlib,base64,json,itertools
import numpy as np
from geometry import Q,TCP,HIT,pt
from sorbonne.model import ARM as M, STAND, fk, mat as transform, last
from scipy.spatial import ConvexHull
class rb:
 BOX=np.array(list(itertools.product([-.5,.5],repeat=3)))
 def world_points(t,v):return v@t[:3,:3].T+t[:3,3]
root=Path.home()/'chess-perception-experiments/lightfit-v3-dec11/arm_visual'
l=json.load(open('../../../cache/volley-views-1213-v1/layout.json'))
g=last(fk(Q,3));tool=g['tool0']
tip=pt(Q)[0]*1000;tcp=pt(Q,TCP)[0]*1000
cam=(tool@np.array([-.0035,-.0956,.045,1]))[:3]*1000
raw=bytearray()
D=dict(tcp=tcp.tolist(),cam=cam.tolist(),tip=tip.tolist(),pivots=[],mesh=[],takes=[])
for b in M['bodies'][1:7]:
 a=g[b['name']]
 D['pivots'].append([*(a[:3,3]*1e3),*(a[:3,:3]@b['axis'])])
def delta(vals):
 vals=np.array(vals)
 return np.diff(vals,axis=0,prepend=np.zeros_like(vals[:1])).T.copy().tobytes()
def add(link,mat,V,N,faces):
 V=np.rint(V*25)
 assert np.abs(V).max()<32767
 N=np.rint(np.clip(N,-1,1)*126)
 arr=np.hstack([V,N]).astype(np.int32)[faces.ravel()]
 uniq,ii,ff=np.unique(arr,axis=0,return_index=True,return_inverse=True)
 ids=np.argsort(ii); u=uniq[ids]
 ff=np.argsort(ids)[ff.flatten()].reshape(-1,3)
 assert len(u)<65535
 raw.extend(delta(u[:,:3].astype('<i2')))
 raw.extend(delta(u[:,3:].astype('i1')))
 raw.extend(delta(ff.astype('<u2')))
 D['mesh'].append([link,mat,len(u),len(ff)])
def plain(link,mat,V,faces,t):
 V=np.array(V);faces=np.array(faces)
 tri=V[faces];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 n/=np.maximum(1e-14,np.linalg.norm(n,axis=1)[:,None])
 add(link,mat,rb.world_points(t,tri.reshape(-1,3))*1000,np.repeat(n@t[:3,:3].T,3,axis=0),np.arange(tri.shape[0]*3).reshape(-1,3))
def box(mat,p,sz,tf=tool,link=6):
 faces=[[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]]
 plain(link,mat,rb.BOX*sz+p,faces,tf)
def cyl(mat,p,r,h,N=36):
 a=2*np.pi*np.arange(N)/N
 V=np.array([(r*np.cos(t),r*np.sin(t),s*h/2) for s in (-1,1) for t in a]+[(0,0,-h/2),(0,0,h/2)])+p
 faces=[]
 for i in range(N):
  j=(i+1)%N
  faces.extend([(i,j,j+N),(i,j+N,i+N),(i,2*N,j),(i+N,j+N,2*N+1)])
 plain(6,mat,V,faces,tool)
ids={b['name']:i for i,b in enumerate(M['bodies'][:7])}
for name,path,col in l['parts']:
 if name.endswith('_pad'):
  box(5,[0,0,0],[.027,.065,.0075],g[name]);continue
 raw0=(root/(path+'.msh')).read_bytes()
 nv,nn,_,nf=np.frombuffer(raw0,'<i4',4)
 v,n=np.frombuffer(raw0,'<f4',nv*6,offset=16).reshape(2,-1,3).astype(float)
 f=np.frombuffer(raw0,'<i4',nf*3,offset=16+12*(nn+nv)).reshape((-1,3))
 mat={'0.8158':0,'0.066388':1,'0.28463':2,'0.48667':3}.get(col.split()[0],4)
 link=ids.get(name,6)
 # Collapse very fine details, preserving material edges and normals at creases.
 cell=(5.4 if link<4 else 3.2 if link<6 else 1.35) if nf>4000 else (.66 if link==6 else .96)
 cell*=.98
 _,inv=np.unique((v*1000/cell).round().astype(int),return_inverse=True,axis=0)
 inv=inv.ravel();num=np.bincount(inv)
 vv=np.stack([np.bincount(inv,weights=col)/num for col in v.T],axis=1)
 ix=inv[f]; valid=(np.diff(np.sort(ix,axis=1),axis=1)!=0).all(axis=1)
 vf=f[valid]
 normal_key=np.hstack([inv[:,None],np.round(n*3).astype(int)])
 _,ix=np.unique(normal_key,axis=0,return_inverse=True);ix=ix.flatten()
 nn=np.stack([np.bincount(ix,weights=col) for col in n.T],axis=1)
 nn/=np.maximum(1e-10,np.linalg.norm(nn,axis=1,keepdims=True))
 add(link,mat,rb.world_points(g[name],vv[inv])*1000,nn[ix]@g[name][:3,:3].T,vf)
for a in l['attachments']:
 if a['name']=='C5_wrist_camera_plate':plain(6,4,np.array(a['vertices'])+a['p'],a['triangles'],tool)
cyl(2,(0,0,.013),.049,.026,64);cyl(4,(0,0,.021),.0493,.0015,64)
box(5,[-.0055,-.092,.0184],[.035,.035,.007])
box(0,[-.0035,-.0956,.0335],[.042,.042,.023]);box(4,[-.0035,-.0956,.04445],[.040,.040,.0021])
for i in [-1,1]:
 x=-.0035+.009*i;y=-.0956
 cyl(2,(x,y,.04565),.0072,.0016);cyl(5,(x,y,.04615),.0056,.001);cyl(3,(x,y,.04655),.003,.0005);cyl(1,(x,y,.04675),.002,.0003)
box(5,[-.030,-.093,.025],[.013,.014,.011])
for x in (-.023,.023):
 cyl(2,(x,-.042,.016),.00325,.003);cyl(5,(x,-.042,.0176),.0017,.0002,6)

for a in M['attachments'][18:30]:
 tf=g[a['body']]@transform(a['p'],a['q'])
 if 'size' in a:box(1,[0,0,0],a['size'],tf,1)
 else:plain(1,4,a['vertices'],a['faces'],tf)
for name,parts in STAND.items():
 if 'slot' in name or 'bolt' in name:continue
 shade=11 if name=='working_surface' else 12 if 'guard' in name or 'Clear_span' in name else 10
 for a in parts:
  v=np.array(a['vertices'])
  if len(v)>48:
   v=np.unique(np.rint(v*1000),axis=0)*.001
  hull=ConvexHull(v)
  f=hull.simplices.copy()
  A,B,C=v[f].transpose(1,0,2);mask=np.sum(np.cross(B-A,C-A)*hull.equations[:,:3],axis=1)<0
  f[mask]=f[mask,::-1];plain(8,shade,v,f,np.eye(4))
print('mesh',len(D['mesh']),len(zlib.compress(raw,9)))
D['q0']=Q.tolist()
D['winter']=json.load(open('winter_check.json'))
for name in ['approach','series']:
 a=np.load('ur07/4/'+name+'.npy')
 t=a[:,0]-a[0,0];q=a[:,1:7];v=a[:,7:13]
 assert np.allclose(np.diff(t),.002,rtol=0.,atol=1.e-10)
 acc=np.diff(v,axis=0,prepend=v[:1])/.002
 z=pt(q)[:,2]-tip[2]/1000
 vz=(pt(q+v*.00001)[:,2]-pt(q-v*.00001)[:,2])/.00002
 hit=np.where((z[:-1]<0)&(z[1:]>=0)&(vz[:-1]>.17))[0]
 hits=[float(i-z[i]/(z[i+1]-z[i])) for i in hit]
 x=np.c_[q-Q,z,vz,a[:,13],acc[:,1],acc[:,3]]
 D['scale']=[1.e6]*6+[1.e6,1.e5,1.e5,1.e3,1.e3]
 X=np.rint(x*D['scale']).astype('<i4')
 raw.extend(delta(X))
 D['takes'].append(dict(n=len(q),dt=2,hits=hits))
 print(name,len(t),z.min(),z.max(),hits)
D['bin']=base64.b64encode(zlib.compress(raw,9)).decode()
p=Path('replay_data.json');p.write_text(json.dumps(D,separators=(',',':'),allow_nan=False))
print(p.stat().st_size)

