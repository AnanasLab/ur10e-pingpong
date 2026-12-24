import sys
sys.path.insert(0,'vision49_live')
import robust as m
import numpy as np
from plate import FACE,SHIFT
side=m.SideDetections();tr=m.Tracker();bf=m.Ballistic(m.BASE_LAG-np.array(m.CAL['relative_lag_s']),FACE+SHIFT)
for i in range(120):
 ts=np.full(3,i/60.)
 det=np.array([[130,100,33,35,.91],[49,215,39,45,.8],[0,0,0,0,0.]])
 clean=side.clean(ts,det)
 assert clean[1,4]==0 and clean[0,4]>.9
 assert tr.push(ts,clean[:,4]<=0,clean) is None
 assert bf.push([(ts[0],0,*m.ray(0,m.view(0,clean[0])))],None) is None
assert bf.flight==0
print('negative passed',side.size)
