"""Offline only. Run from PingField with bash localbench observed.py."""
from pathlib import Path
import csv, json, sys, math
import numpy as np
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'station'))
from model import blade, poses, Q, DELTA
from jog.motion import feedback
from sorbonne_control.control import jac

def frame(q):
    return poses(feedback(q,181))

def analyze(path,hit=None):
    f=json.loads(path.read_text())
    if not isinstance(f,dict) or not f.get('summary',{}).get('hardware') or not f['summary']['stopped'] or not f['summary']['decisions']:
        return
    log=f['log']
    t=np.array([r['t'] for r in log])
    t-=t[0]
    dq=np.array([r['dq'] for r in log])
    g=np.array([r['goal'] for r in log])
    cmd=np.array([r['command'] or np.zeros(5) for r in log])
    # RTDE encoder velocity mapped to the rubber centre, including rotation
    F=[frame(r['q']) for r in log]
    v=np.array([(blade(x)[2]@d)[2] for x,d in zip(F,dq)])
    tcp=np.array([(jac(x)@d)[:3] for x,d in zip(F,dq)])
    zg=np.array([blade(frame(q))[0][2] for q in g])
    vg=np.diff(zg)/.008
    qdg=np.diff(g,axis=0)/.008
    out=dict(id=path.parent.name if hit else path.stem,with_ball=int(bool(hit)),dt_max_ms=np.diff(t).max()*1000,
             requested_vz=cmd[:,2].max(),goal_vz=vg.max(),actual_vz_up=v.max(),actual_vz_down=v.min(),
             actual_tcp_speed=max(r['speed'] for r in log),goal_abs_dq=np.abs(qdg).max(),
             goal_norm_dq=np.linalg.norm(qdg,axis=1).max(),goal_abs_ddq=np.abs(np.diff(qdg,axis=0)).max()/.008,
             actual_tcp_reconstruction_error=max(abs(np.linalg.norm(tcp,axis=1)-np.array([r['speed'] for r in log]))),
             first_active_hit_normal=hit['up'] if hit else '',first_active_hit_vz=np.interp(hit['t'],t,v) if hit else '')
    for ms in (16,40,80,120,200,248):
        # Net delta v over a fixed window. Ignore windows crossing telemetry gaps.
        n=ms//8
        span=t[n:]-t[:-n]
        good=abs(span-ms/1000)<1e-5
        a=((v[n:]-v[:-n])/span)[good]
        out['az_max_'+str(ms)+'ms']=a.max()
        out['az_min_'+str(ms)+'ms']=a.min()
    return out

def cycle(h,e,k=.1117,g=9.81):
    s=math.sqrt(g/k)
    launch=s*math.sqrt(math.expm1(2*k*h))
    fall=s*math.sqrt(-math.expm1(-2*k*h))
    T=(math.atan(launch/s)+math.atanh(fall/s))/math.sqrt(g*k)
    u=(launch-e*fall)/(1+e)
    return dict(height_m=h,e=e,T_s=T,v_hit=u,amin=4*u/T,a_sine=2*math.pi*u/T)

if __name__=='__main__':
    runs=sorted((root/'raw').glob('vision.*'),key=lambda p:float((p/'armed.json').read_text()))
    hits=json.loads((root/'contacts.json').read_text())
    rows=[analyze(p/'motion.json',h[1]) for p,h in zip(runs[1:],hits)]
    dry=root.parent/'PingDrive'/'raw'
    for f in [*sorted(dry.glob('*.json')),*sorted(dry.glob('series-*/*-trial-*.json'))]:
        if not f.name.endswith('.after.json'):
            r=analyze(f)
            if r:
                if f.parent!=dry: r['id']=f.parent.name+'/'+r['id']
                rows.append(r)
    for name,data in [('observed',rows),('required',[cycle(h,e) for h in (.2,.26,.30,.50,.75,1.) for e in (.72,.78,.85,.9)])]:
        with (root/(name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=data[0].keys())
            writer.writeheader()
            for row in data:
                writer.writerow({k:round(float(v),6) if isinstance(v,(float,np.floating)) else v for k,v in row.items()})
    J=blade(frame(Q))[2]
    w=np.linalg.solve(J,[0,0,1,0,0,0])
    print('mm from TCP',1000*DELTA,'dq per m/s',w)
    for scale,acc,limit in [(1,3,.08),(1.3,6,.09)]:
        print('Vertical translation, fixed attitude from rest. Bounds from qdot / norm / TCP and qdd',.14*scale/max(abs(w)),.24*scale/np.linalg.norm(w),limit,acc/max(abs(w)))
    for row in rows[:3]: print({k:round(float(v),4) for k,v in row.items() if k!='id'})
    print('N',len(rows))
