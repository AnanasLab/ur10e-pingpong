import xml.etree.ElementTree as ET,numpy as np,mujoco as m
t=ET.parse('paper.xml')
for i in list(t.find(".//body[@name='racket']"))+list(t.find('contact'))[-3:]:print(ET.tostring(i,encoding='unicode')[:250])
M=m.MjModel.from_xml_path('paper.xml'); D=m.MjData(M);m.mj_resetDataKeyframe(M,D,0);m.mj_forward(M,D)
for i in range(M.ngeom):
 k=M.geom(i)
 if k.name in ('rubber','obj_racket_0') or np.linalg.norm(D.geom_xpos[i]-D.body('racket').xpos)<.055:print(k.name,D.geom_xpos[i].round(5),k.size.round(4),k.friction)
print(D.qpos, D.body('tool0').xpos,D.body('tool0').xmat)
