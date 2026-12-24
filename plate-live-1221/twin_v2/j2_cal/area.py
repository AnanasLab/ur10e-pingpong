from plate import *
from scipy.spatial import ConvexHull
import itertools,json
d='logs/real-1798119996328599937/'
a=np.load(d+'rally.npz');s=a['steps'];s=s[s[:,1]>0]
off,B=attach(**dict(np.load(d+'mount.npz')))
g=geometry(off,B);m=g.model;data=g.data
q=a['serve_q'];g.query(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]),.01)
R=data.geom_xmat[0].reshape(3,3).copy()
def hull(v):
 v=np.unique(np.round(v*1000,1),axis=0)
 if len(v)<3:return v.tolist()
 return v[ConvexHull(v,qhull_options='QJ').vertices].tolist()
out={'planes':[],'shapes':[]}
for i in range(5,m.ngeom):
 if m.geom_type[i]==6:v=np.array(list(itertools.product([-1,1],repeat=3)))*m.geom_size[i]
 else:
  j=m.geom_dataid[i];l=m.mesh_vertadr[j];v=m.mesh_vert[l:l+m.mesh_vertnum[j]]
 v=(v@data.geom_xmat[i].reshape(3,3).T+data.geom_xpos[i])@R
 name=g.names[i] if i<391 else m.geom(i).name
 if i<391 and not name.startswith(('working_surface','guard','Clear','Printed')):continue
 out['shapes'].append([name,hull(v[:,:2]),hull(v[:,1:])])
for key in ['working_surface','Clear_span_robot','Clear_span_outside','guard_near','guard_far','guard_robot_panel_a','arm_bat_plate','arm_forearm_link']:
 v=[i for i in out['shapes'] if i[0]==key]
 for k in (1,2):
  y=np.vstack([i[k] for i in v]);print(key,k,y.min(0),y.max(0))
L=fk(s[:,3:9],167)
for k,x in [('plate',L['tool0'][:,:3,3]+L['tool0'][:,:3,:3]@off),('tcp',L['tcp'][:,:3,3])]:
 print(k,'base',1000*x.min(0),1000*x.max(0));u=x@R*1000;print('stand',u.min(0),u.max(0))
 out[k]=u[::12].round(1).tolist();out[k+'box']=[u.min(0).round(1).tolist(),u.max(0).round(1).tolist()]
out['R']=R.tolist()
Path('twin_v2/j2_cal/area.json').write_text(json.dumps(out,separators=(',',':')))
