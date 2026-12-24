"""Private rally instance of the Winter guard. All stock scene collision meshes stay active."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from sorbonne_control import control as ctrl
from sorbonne.proximity import StandProbe, compile_xml, mj, Config, fk, last, Q0, STAND
import importlib.util
import xml.etree.ElementTree as ET
from itertools import combinations

FACE=np.array([.100,-1.030,.15708])
SHIFT=np.array([0.,.05,.055])
WIDTH=.03960
Q=np.load('qwin.npy')
# Box size and centre in the frame of the aluminium playing face, including edge lips.
SHAPES={'plate':([.160,.158,.008],[0,0,-.001]),
        'ribs':([.160,.158,.006],[0,0,-.008]),
        'keel':([.021,.083,.012],[0,-.037,-.011]),
        'handle':([.040,.075,.040],[0,.041275,-.02508])}
def attach(q,x,R):
    T=ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]])['tool0']
    return T[:3,:3].T@(x-T[:3,3]), T[:3,:3].T@R

def geometry(pos=None,rot=None):
    fmt=lambda v:' '.join(map(str,v))
    probe=StandProbe.__new__(StandProbe)
    xml,owners=compile_xml(Config(engine="mujoco",robot=True),{},last(fk(Q0,0)),limits=True)
    root=ET.fromstring(xml)
    # Omit only the Winter competition plane at the front table edge.
    # Physical table, panels, frame and five other planes remain in the model.
    world=root.find('worldbody')
    front=world.find("geom[@name='limit_front__0']")
    if front is None or 'limit_front' in STAND or owners.get(front.get('name'))!='limit_front':
        raise RuntimeError('Unexpected Winter envelope geometry')
    world.remove(front)
    wrist=root.find(".//body[@name='tool0']")
    for key,(size,center) in (SHAPES.items() if pos is not None else ()):
        name="arm_bat_"+key
        ET.SubElement(wrist,'geom',name=name,type='box',size=fmt(np.array(size)*.5),
                      pos=fmt(pos+rot@center),quat=fmt(np.roll(Rotation.from_matrix(rot).as_quat(),1)))
        owners[name]='tool0'
    probe.model=m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    probe.data=mj.MjData(m)
    probe.names=[owners[m.geom(i).name] for i in range(m.ngeom)]
    fixed=np.array([name in STAND or name.startswith('limit_') for name in probe.names])
    probe.parts=np.flatnonzero(fixed);probe.arm=np.flatnonzero(~fixed)
    probe.keys=[m.body(i).name for i in range(m.nbody) if m.body_mocapid[i]>=0]
    probe.ids=[m.body(k).mocapid[0] for k in probe.keys]
    return probe

def arm_profile():
    spec=importlib.util.spec_from_file_location('rally_control',ctrl.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The Winter contest angle box is not the UR workspace. Keep physical limits.
    module.LOW=np.radians([-360,-360,-180,-360,-360,-360])
    module.HIGH=-module.LOW
    module.MIN=np.r_[module.LOW,ctrl.MIN[6]]
    module.MAX=np.r_[module.HIGH,ctrl.MAX[6]]
    module.StandProbe=geometry
    return module

def rally_controller(mount):
    module=arm_profile()
    # Same requested accelerations as in training. Keep Winter speed, stop path,
    # TCP, actual state and RTDE limits. UR and shared Winter are never modified.
    module.ACC=np.r_[[6.,6.,6.,9.,9.,6.],ctrl.ACC[6]]
    module.StandProbe=lambda:geometry(*mount)
    parts=['bat_'+name for name in SHAPES]
    # The body fixed to the tool meets its own fingers by construction. Check
    # every plate component against the stand, the camera and upstream links.
    ignore=list(combinations(parts,2))
    for link in ['left','right']:
        for name in ['inner_finger_pad','inner_finger','outer_finger','inner_knuckle']:
            ignore.extend((p,link+'_'+name) for p in parts)
    module.ARM=dict(ctrl.ARM,ignored_self=list(ctrl.ARM['ignored_self'])+ignore)
    return module.Controller()

