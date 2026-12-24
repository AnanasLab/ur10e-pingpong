"""Stock Sorbonne cameras. The paddle surface at rest is 0.16 m above the UR base plane."""
from placement import Q,P,ctrl,ik
from sorbonne.model import cameras
import numpy as np
NAMES=('wrist','left','right')
ZERO=np.array([.1,-1.03,.16])
def configure():
    P[:]=ZERO;Q[:]=ik(P)
    return cameras(ctrl.poses(ctrl.target(Q,.0285)))
