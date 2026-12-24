from wrist_load import *
import wrist_load as wl
from validate import preflight
from xml.etree import ElementTree as ET
from sorbonne.mj import pose
from jog.motion import feedback
from sorbonne_control import control as c
from sorbonne.model import ARM
from geometry import here
root=ET.parse(here/"rally/paper.xml").getroot()
W=root.find("worldbody")
W.remove(W.find("body[@name='ball']"))
B=W.find("body[@name='racket']")
W.remove(B)
for k0 in ("contact","keyframe"):
 root.remove(root.find(k0))
frames=c.poses(feedback(Q,3))
for b in ARM["bodies"]:
 n,p=b["name"],b["parent"]
 if b.get("index") is None and p:
  W.find(".//body[@name='%s']"%n).attrib.update(pose(np.linalg.inv(frames[p])@frames[n]))
T=np.eye(4);T[:3,3]=np.fromstring(B.attrib['pos'],sep=' ')
load=ET.SubElement(W.find(".//body[@name='tool0']"),"body",dict(name='blade_load',**pose(np.linalg.inv(frames['tool0'])@T)))
load.append(B.find('inertial'))
wl.model=mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
wl.d=mj.MjData(wl.model)
wl.mass=wl.model.body_subtreemass[wl.root]
wl.prod=lambda x:product(x)
def product(x):
 z=np.zeros(6);mj.mj_mulM(wl.model,wl.d,z,np.array(x));return z
print('with blade',wl.mass,sample(Q,Z,Z)[:12])
for name,rows in [('original',(r[:,1:7],r[:,7:13])),('wrist',counter(w)),('elbow',counter(e))]+[(str(ms),(rows[:,1:7],rows[:,7:13])) for ms,rows in [(120,np.load('ur10/120.npy')),(108,np.load('ur10/108.npy'))]]:
 q,v=rows
 a=np.diff(v,axis=0,prepend=v[:1])/.002
 y=np.array([sample(*row) for row in zip(q,v,a)])
 dyn=y-y[0]
 print(name,'peak ΔF and ΔM',np.linalg.norm(dyn[:,9:12],axis=1).max(),np.linalg.norm(dyn[:,6:9],axis=1).max(),'ΔT1-4',np.max(abs(dyn[:,:4]),axis=0),'Ek',y[:,13].max())
q,v=counter(e)
print('empty elbow preflight',preflight(Q,plan(e),3,controller(),.4))
print('same assumed replay',audit(q,v,np.diff(v,axis=0,prepend=v[:1])/.002,3,controller(),.4))
