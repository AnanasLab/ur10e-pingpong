"""Offline only. Replay fixed Cartesian requests, no hardware sessions."""
import json
import numpy as np
from adapter import D,Q,DT,Planner,feedback,reference,Replay,blade
from model import poses
from sorbonne.model import gap
from sorbonne_control.control import ACC

pos=min(range(256),key=lambda p:abs(1000*gap(poses(feedback(Q,p)))-28.6))

def planned(rows,limit,joint):
    pl=Planner()
    pl.g.tcp_limit=limit
    c=pl.controller
    pl.reset(feedback(np.array(rows[0]['q']),pos))
    err=[];vel=[];rate=[]
    try:
        # Vary only the scale at the joint velocity clamp in adapter.reference
        def scaled(J,v):
            u=np.linalg.solve(J,v)
            scale=max(max(abs(u))/.14,np.linalg.norm(u)/.24)
            return u*min(1.,joint/scale) if scale>1 else u
        # Implement the variable clamp by replaying the same IK with a different bound.
        for r in rows:
            cmd=r['command']
            if cmd is None:c.brake()
            else:
                if joint==1:target=reference(c,np.asarray(cmd))
                else:
                    _,R,J=blade(c.frames)
                    v=J@c.v[:6]
                    dv=np.clip(cmd[:3]-v[:3],[-.0068,-.0068,-.0384],[.0068,.0068,.0384])
                    a=np.clip(121*(-R[:2,1]-cmd[3:])[::-1]*[1,-1]-16*v[3:5],-1.8,1.8)
                    u=scaled(J,np.r_[v[:3]+dv,v[3:5]+DT*a,0.])
                    ticks=np.clip(np.ceil(max(abs(u))/(2*DT)),1,100)
                    scale=ticks*DT*(1-(ticks-1)*DT/max(max(abs(u)),1e-12))
                    target=np.r_[c.x[:6]+u*scale,c.x[6]]
                c.step(target)
                if c.why:raise ValueError(c.why)
            err.append(max(abs(c.x[:6]-r['goal'])))
            vel.append(blade(c.frames)[2][2]@c.v[:6])
            rate.append(max(abs(c.v[:6])))
        return max(err),max(vel),max(rate),vel
    finally:pl.close()

def stats(f):
    d=json.loads(f.read_text());rows=d['log']
    assert {r['seq'] for r in rows}<={r[3] for r in d['rtde']}
    last=[s for s in Replay(4).seq if s['track'][10]][-1]
    hit=last['t']+last['track'][8]
    ts=np.array([r['t']-rows[0]['t']-.25 for r in rows])
    v=[];z=[]
    for r in rows:
        p,_,J=blade(poses(feedback(np.array(r['q']),pos)))
        z.append(p[2]);v.append(J[2]@r['dq'])
    print(f.name[:11],len(rows),'req/actual/travel',max(r['command'][2] for r in rows if r['command']),max(v),np.ptp(z),hit,np.interp(hit,ts,v),ts[np.argmax(v)])
    for limit,joint,acc in [(.08,1,3),(.4,1,3),(.08,3,3),(.4,3,3),(.4,3,6.75)]:
        old=ACC.copy()
        try:
            ACC[:6]=acc
            err,peak,rate,vel=planned(rows,limit,joint)
            if limit==.08 and joint==1:assert err<1e-7,err
            print(limit,joint,acc,round(peak*1000,2),round(rate,3),round(1000*np.interp(hit,ts,vel),2))
        finally:ACC[:]=old
if __name__=='__main__':
    for f in sorted(D.glob('repeat-*.json')):
        if f.name.count('.')==1:stats(f)
