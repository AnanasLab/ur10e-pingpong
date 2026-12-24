"""Offline comparison using logged optical-policy targets. No sockets, no hardware drivers."""
import sys,os,json
from pathlib import Path
import numpy as np, torch as t
D=Path(__file__).resolve().parent
lab=(D/'../../../new-chat-2/outputs/Sorbonne').resolve()
sys.path[:0]=[str(lab),str(lab/'MacPhysics'),str(D.parent/'PingRestitution/raised')]
os.environ['MUJOCO_GL']='disable'
from sorbonne_control import control as ctl
from sorbonne_control.environment import due
from sorbonne.model import angle
import arm,stroke
t.set_num_threads(1)
dt=ctl.DT
assert dt==arm.D==.008
rows=[json.loads(s) for s in (D/'shadow.jsonl').read_text().splitlines()]
data=json.loads((D/'metrics.json').read_text())
def run(c,m,hz,lag,rise):
    stroke.configure(6,True)
    stroke.RISE=rise
    end=m['second']['time']-.070
    start=next(i for i,r in enumerate(rows) if r['launch'] and r['t']>m['first']['time'])
    commands=[r for r in rows[start:] if r['end']<=end and 'cmd' in r]
    a=arm.Arm(1,'cpu')
    # Fixed approximate jaw opening. Only the reference arm and gripper are modelled.
    c.reset(np.r_[a.q0.numpy(),angle(175)])
    def pose():
        q=t.tensor(c.x[None,:6],dtype=t.float32)
        v=t.tensor(c.v[None,:6],dtype=t.float32)
        return q,v,a.fk(q)
    q,v,F=pose()
    xyz=F[0].numpy()[0]
    tcp=ctl.tcp(c.x)[:3,3]
    p0=xyz.copy(); tr=[]; index=0;decisions=0
    for j in range(int((end-commands[0]['end']+.025)/dt)):
        now=commands[0]['end']+j*dt
        if j>=due(decisions,hz):
            while index+1<len(commands) and commands[index+1]['end']<=now:index+=1
            decisions+=1
        cmd=t.tensor([commands[index]['cmd']])
        goal=a.goal(q,v,F,cmd)[0].numpy()
        c.step(np.r_[goal,c.x[6]])
        q,v,F=pose()
        new=F[0].numpy()[0]
        ntcp=ctl.tcp(c.x)[:3,3]
        tr.append([np.linalg.norm(ntcp-tcp)/dt,(new[2]-xyz[2])/dt,*(new-p0),*F[1][0].numpy()])
        tcp=ntcp;xyz=new
    tr=np.array(tr)
    # Intersect measured incoming arc with the simulated moving surface.
    t0=commands[0]['end']
    delta=t0+(np.arange(len(tr))+1)*dt+lag-end
    b=m['second']
    v=np.array(b['v_in'])
    ball=np.array(b['point_mm'])[None,:]/1000+delta[:,None]*v
    ball[:,2]+=.5*(-9.81+.12*v[2]**2)*delta**2
    n=tr[:,5:8]
    sep=((ball-tr[:,2:5])*n).sum(1)-.020
    indices=np.flatnonzero((delta>-.080)&(sep<=0))
    if not len(indices):raise ValueError('No intercept')
    k=indices[0]
    assert k>0 and sep[k-1]>0
    f=sep[k-1]/(sep[k-1]-sep[k])
    interp=lambda a:a[k-1]*(1-f)+a[k]*f
    r=interp(ball-tr[:,2:5])-.02*interp(n)
    vp=tr[k,1]
    vn=np.dot((tr[k,2:5]-tr[k-1,2:5])/dt,interp(n))-np.dot((n[k]-n[k-1])/dt,r)
    return [max(tr[:k+1,0]),vp,np.linalg.norm(r)*1000,c.braked,vn,float(interp(delta))*1000]
def main():
    results=[]
    settings=[(15,.4,.75,3.,4.8),(60,.4,.75,3.,4.8),(60,.4,1.125,3.,4.8),(60,.4,.75,7.875,4.8),(60,.4,1.125,7.875,4.8),(60,.08,.75,3.,4.8)]
    settings.extend([(60,.4,.75,a,4.8) for a in (3.6,4.5,6.,6.75,9.)]+[(15,.4,.75,7.875,4.8)])
    speed=ctl.SPEED.copy();acc=ctl.ACC.copy()
    try:
        for hz,cap,w,alpha,rise in settings:
            ctl.SPEED[:6]=w;ctl.ACC[:6]=alpha
            c=ctl.Controller(guard=ctl.Guard(tcp_limit=cap,stand_margin=.005,self_margin=.007),reaction_s=.04)
            try:
                vals=np.array([run(c,m,hz,.070,rise) for m in data])
                print(hz,cap,w,alpha,'median',np.round(np.median(vals,0),3),'vn',np.round(vals[:,4],3))
                sweep={str(lag):[run(c,m,hz,lag,rise) for m in data] for lag in [.054,.086]}
                results.append(dict(hz=hz,tcp=cap,joint=w,accel=alpha,samples=vals.tolist(),lag_tests=sweep))
            finally:c.close()
    finally:
        ctl.SPEED[:]=speed;ctl.ACC[:]=acc
    (D/'sorbonne_replay.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
