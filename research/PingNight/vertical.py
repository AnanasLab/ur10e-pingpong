"""Pure normal authority test of the planner, no contact or hardware."""
from lab import goal,pose
from rig import ctrl,configure,Q
import json, numpy as np
configure()
rows=[]
for request in (.13,.185,.25,.35):
    c=ctrl.Controller()
    c.x=ctrl.target(Q,.0285)
    c.frames=ctrl.poses(c.x)
    peak=[]
    z=[]
    for j in range(62*7):
        t=(j%62)/62.
        vz=request*(1-4*abs(t-.5))
        cmd=goal(c,np.array([0.,0.,vz,0.,0.]))
        c.step(ctrl.target(cmd,.0285))
        p,B,v=pose(c)
        if j>=62*2:
            peak.append(v[2])
            z.append(p[2])
    c.close()
    row=dict(request=request,period=.496,peak=float(max(peak)),z_span=float(np.ptp(z)))
    print(row)
    rows.append(row)
json.dump(rows,open("vertical.json","w"),indent=2)
