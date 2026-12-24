"""Condense the articulated Lab model into six moving links and make an independent test fixture."""
import numpy as np, mujoco as mj
from xml.etree import ElementTree as ET
from pathlib import Path
import json
from scipy.spatial.transform import Rotation
tr=ET.parse('paper.xml').getroot()
world=tr.find("worldbody")
arm=json.loads(Path("arm.json").read_text())
q0=np.array(arm["q"])
orig=mj.MjModel.from_xml_path("paper.xml")
o=mj.MjData(orig); mj.mj_resetDataKeyframe(orig,o,0);mj.mj_forward(orig,o)
assert np.allclose(q0,o.qpos[:6])
blade=world.find("body[@name='racket']")
T=o.body('tool0');B=o.body('racket')
r=T.xmat.reshape(3,3).T
def s(x):return ' '.join(map(str,x))
b=ET.SubElement(world.find(".//body[@name='tool0']"),'body',dict(name='blade_mass',pos=s(r@(B.xpos-T.xpos)),quat=s(np.roll(Rotation.from_matrix(r@B.xmat.reshape(3,3)).as_quat(),1))))
b.append(blade.find('inertial'))
world.remove(blade);world.remove(world.find("body[@name='ball']"))
for name in ['contact','keyframe']:tr.remove(tr.find(name))
m=mj.MjModel.from_xml_string(ET.tostring(tr,encoding='unicode'));d=mj.MjData(m)
d.qpos[:]=q0;mj.mj_forward(m,d)
params=[]
for j in range(6):
 ids=[j+2] if j!=5 else range(7,m.nbody)
 R=d.xmat[j+2].reshape(3,3)
 mass=m.body_mass[list(ids)]
 c=mass@d.xipos[list(ids)]/mass.sum()
 I=np.zeros((3,3))
 for i in ids:
  u=d.xipos[i]-c
  A=d.ximat[i].reshape(3,3)
  I+=A@np.diag(m.body_inertia[i])@A.T+m.body_mass[i]*((u@u)*np.eye(3)-np.outer(u,u))
 params.append((mass.sum(),R.T@(c-d.xpos[j+2]),R.T@I@R))
def test(q,v,a):
 d.qpos[:]=q;d.qvel[:]=v;d.qacc[:]=a
 mj.mj_inverse(m,d);mj.mj_rnePostConstraint(m,d)
 f=d.cfrc_int[2].copy()
 f[:3]+=np.cross(d.subtree_com[1]-d.xpos[1],f[3:])
 return np.r_[f[3:],f[:3]]
z=np.zeros(6);base=test(q0,z,z)
rng=np.random.default_rng(358)
q=q0+rng.uniform(-.22,.22,(512,6))
v=rng.uniform(-.5,.5,(512,6));a=rng.uniform(-6.,6.,(512,6))
expected=np.array([test(*args)-base for args in zip(q,v,a)])
mass,com,I=map(np.array,zip(*params))
print('mass',mass,'blade',B.xpos,'base',base)
np.savez('rigid.npz',mass=mass,com=com,I=I,q=q,v=v,a=a,expected=expected)
