exec(open('twin_v2/j2_cal/area.py').read().split('def hull')[0])
L=fk(s[:,3:9],167)
i=m.geom('arm_forearm_link').id
jlist=[j for j in g.parts if g.names[j]=='Clear_span_robot']
id=m.body('forearm_link').mocapid[0]
l=L['forearm_link'];rot=np.roll(Rotation.from_matrix(l[:,:3,:3]).as_quat(),1,axis=1)
p=np.empty(6);best=1
for k in range(len(l)):
 data.mocap_pos[id]=l[k,:3,3];data.mocap_quat[id]=rot[k]
 mj.mj_kinematics(m,data);mj.mj_camlight(m,data)
 mj.mj_fwdPosition(m,data)
 for j in jlist:
  val=mj.mj_geomDistance(m,data,i,j,best,p)
  if val<best:
   best=val;record=(k,j,p.copy())
print(len(l),best,record,(record[2].reshape(2,3)@R)*1000)
