"""Test straight, vertical motion in the measured pose with original guards, offline only."""
import numpy as np,json
from fit import pos,root,dt
from adapter import Planner, feedback, reference, Q
from model import blade,poses
w=np.asarray(json.loads((root/'sim'/'drive.json').read_text())['weights'])
def sweep(period,amp):
    arm=Planner()
    start=feedback(Q,pos)
    arm.reset(start)
    c=arm.controller
    q=start
    out=[];history=[Q]*len(w)
    try:
        for j in range(round(4*period/dt)):
            t=j*dt
            cmd=np.array([0.,0.,-amp*np.cos(2*np.pi*t/period),0.,0.])
            c.step(reference(c,cmd))
            if c.why or np.max(abs(c.x[:6]-Q))>.075:return None
            if arm.g.path(q,c.x):return None
            history=[c.x[:6]]+history[:-1]
            old=q
            q=feedback(w@np.stack(history),pos)
            if np.max(abs(q[:6]-c.x[:6]))>.030:return None
            p,R,J=blade(poses(q))
            v=J[:3]@((q[:6]-old[:6])/dt)
            out.append([t,p[2],v[2],(blade(c.frames)[2][:3]@c.v[:6])[2]])
    finally:arm.close()
    a=np.array(out);a=a[a[:,0]>=period*2]
    return dict(period=period,request=amp,z_mm=np.ptp(a[:,1])*1000,peak_up=1000*a[:,2].max(),
          ref_up=1000*a[:,3].max(),max_acc=np.max(np.diff(a[:,2]))/dt)
if __name__=='__main__':
    data=[]
    for T in [.20,.25,.30,.40,.50,.60,.80]:
        samples=[s for a in [.04,.08,.12,.24,.40] if (s:=sweep(T,a))]
        best=max(samples,key=lambda x:x['peak_up'])
        print(T,round(best['request'],3),round(best['peak_up'],1),round(best['z_mm'],1))
        data+=samples
    (root/'waves.json').write_text(json.dumps(data,indent=2))
