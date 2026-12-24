"""Private MuJoCo experiment, never imported by the physical controller."""
import importlib.util
from pathlib import Path
import numpy as np
from sorbonne_control import control as stock
from sorbonne.proximity import StandProbe, compile_xml, mj, Config, fk, last, Q0, STAND

class BenchGeometry(StandProbe):
    """Use the same physical stand and all robot links, without virtual contest walls."""
    def __init__(self):
        xml,owners=compile_xml(Config(engine="mujoco",robot=True),{},last(fk(Q0,0)),limits=False)
        self.model=m=mj.MjModel.from_xml_string(xml)
        self.data=mj.MjData(m)
        self.names=[owners[m.geom(i).name] for i in range(m.ngeom)]
        self.parts=np.flatnonzero([k in STAND for k in self.names])
        self.arm=np.flatnonzero([k not in STAND for k in self.names])
        self.keys=[m.body(i).name for i in range(m.nbody) if m.body_mocapid[i]>=0]
        self.ids=[m.body(k).mocapid[0] for k in self.keys]
def load_profile():
    spec=importlib.util.spec_from_file_location('plate_private_sim',stock.__file__)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    m=mj.MjModel.from_xml_path(str(Path(__file__).with_name('plate.xml')))
    module.LOW,module.HIGH=m.jnt_range[:6].T.copy()
    module.MIN=np.r_[module.LOW,stock.MIN[6]]
    module.MAX=np.r_[module.HIGH,stock.MAX[6]]
    module.ACC=np.r_[[6.,6.,6.,9.,9.,6.], stock.ACC[6]]
    module.StandProbe=BenchGeometry
    for v in (module.LOW,module.HIGH,module.MIN,module.MAX,module.ACC):v.setflags(write=False)
    return module
ctrl=load_profile()
