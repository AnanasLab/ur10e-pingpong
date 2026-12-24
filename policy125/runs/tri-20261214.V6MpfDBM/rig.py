"""Camera extrinsics are set in this simulation process only."""
from pose_select import select,Q,P
from sorbonne.model import RIG,cameras
from scipy.spatial.transform import Rotation
from drive import ctrl
import numpy as np
NAMES=('wrist','left','right')
STOCK={k:np.array(RIG[k]['T_parent_optical']) for k in NAMES[1:]}
def configure(pose):
    select('low' if pose=='low' else 'high')
    for k,T in STOCK.items():
        a=T.copy()
        if pose=='up':a[:3,:3]=T[:3,:3]@Rotation.from_euler('x',23,degrees=True).as_matrix()
        RIG[k]['T_parent_optical']=a.tolist()
    return cameras(ctrl.poses(ctrl.target(Q,.0285)))
