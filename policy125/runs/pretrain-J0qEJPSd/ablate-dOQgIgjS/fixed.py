"""Only the original mount and original paddle zero. Simulated camera and robot."""
import numpy as np, os, sys, json
from closed import Trial
import closed
from simworker import tool, P, read
from early import startup,Noise
from checked_policy import action

from drive import ctrl,issue
import simworker
class Fixed(Trial):
    variant='base'
    def __init__(self,*a):
        super().__init__(*a)
        self.ref=ctrl.Controller()
        self.normal=self.tracker.forecast
        self.tracker.forecast=self.observe
    def reset(self):
        self.last_xy=None
        self.last_n=None
        self.last_s=-10.
        super().reset()
        self.ref.reset()
        self.ref.x=self.env.controller.x.copy()
        self.ref.frames=ctrl.poses(self.ref.x)
        simworker.issue=self.command
    def command(self,c,obs,j,amp,tilt,xy):
        if not self.variant.startswith('ref'):
            return issue(c,obs,j,amp,tilt,xy)
        model=self.ref
        virtual=dict(q=model.x[:6],dq=model.v[:6])
        goal=issue(model,virtual,j,amp,tilt,xy)
        model.step(ctrl.target(goal,.0285))
        return goal
    def observe(self,t):
        if self.variant!='base' and not self.task.touch:
            return startup(self.tracker._frames.values(),t,self.tracker.calib,Noise(np.hypot(.45,.20),.0015,.0005,.25))
        return self.normal(t)
    def features(self):
        x=super().features()
        now=.008*self.tt
        if self.variant in ['hold','lead','ref_hold','ref_lead']:
            if x[14]>0:
                self.last_xy=x[6:8]/8
                if self.variant.endswith('lead'):
                    self.last_xy=self.last_xy+np.clip(x[3:5]*3,-.18,.18)*.18
                self.last_n=self.tilt.copy()
                self.last_s=now
            if now-self.last_s<=.24:
                xy=(tool(self.env.controller)-P)[:2]
                self.lead=np.clip(5*(self.last_xy-xy),-.12,.12)
                self.tilt=self.last_n.copy()
        return x
def proxy(part,n):
    os.environ['PING_LOFT']='1'
    import simworker
    orig=simworker.np.memmap
    simworker.np.memmap=lambda *a,**kw: np.zeros((1,3,320,320,3),dtype='uint8')
    try: s=Fixed(0,"")
    finally:simworker.np.memmap=orig
    with np.load('kin-projection-48.npz') as f: m=dict(f)
    rows=[]
    for seed in range(130001+part,130001+n,4):
        for variant in ['base','early','hold','lead','ref','ref_hold','ref_lead']:
            s.variant=variant
            s.start("proxy")
            s.seq=seed
            s.reset()
            s.jitter=np.random.default_rng([seed,8989])
            s.bias=s.jitter.normal(0,.45,(3,2))
            s.t0=s.jitter.normal(0,.0015,3)
            x=s.features()
            for j in range(384):
                x,_,done=s.step(action(m,x,s),None)
                if done or len(s.task.touch)>=6: break
            h=s.previous if done else [float(h[0]) for h in s.task.touch]
            rows.append(dict(seed=seed,variant=variant,flights=int(sum(np.diff(h)>=.2)),blocks=s.blocks))
    s.task.close()
    json.dump(rows,open('dev'+str(part)+'.json','w'))
if __name__=='__main__' and sys.argv[1]=='proxy':proxy(*map(int,sys.argv[2:]))

def collect(i,c,rep):
    mode='ref'
    closed.configure_mode("low")
    s=Fixed(i,"full")
    s.variant=mode
    with np.load('kin-projection-48.npz') as f: m=dict(f)
    c.send('ready')
    for k in range(rep):
        seed=100001+i+8*k
        s.start("rgb")
        s.seq=seed
        s.reset()
        s.jitter=np.random.default_rng([seed,8989])
        s.bias=s.jitter.normal(0,.45,(3,2))
        s.t0=s.jitter.normal(0,.0015,3)
        x=s.features()
        start_z=float(read(s.env,'ball')[0][2]-P[2])
        first=None
        for j in range(384):
            if first is None and not s.task.touch and x[14]>0: first=s.tt
            a=action(m,x,s)
            x,_,done=s.step(a,c)
            if done or len(s.task.touch)>=6: break
        h=s.previous if done else [float(h[0]) for h in s.task.touch]
        q=s.oldqueue if done else s.queue
        # Queue timestamp at the start of the first of two low-level ticks.
        start=first*.008 if first is not None else None
        arrived=False
        if first is not None and h:
            # Was any packet computed with fresh tracking scheduled in time?
            # This is not yet a measure of how much the face moved.
            arrived=any(np.ceil(a/8)*.008<h[0] for _,a in q.history[first:first+2])
        dt=np.diff(h)
        row=dict(mode=mode,seed=seed,z0=start_z,first_s=start,cmd_nominal_ms=closed.schedules(seed,'random')[3],
            lead70=int(bool(h) and first is not None and start+.070<=h[0]),on_time=int(arrived),hits=len(h),
            flights=int(sum(dt>=.20)),loss_short=int(bool(len(dt)) and dt[-1]<.20),blocked=s.blocks,
            timed_out=int(not done and len(h)<6),ticks=j+1,times_s=h)
        c.send(row)
    c.send('done')
    s.task.close()

if __name__=='__main__' and sys.argv[1]=='rgb':
    closed.collect=collect
    closed.open=lambda name,*a,**kw: open('fixed.jsonl' if name=='closed.jsonl' else name,*a,**kw)
    closed.main(8)
