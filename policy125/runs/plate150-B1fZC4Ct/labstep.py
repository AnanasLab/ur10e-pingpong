"""Sorbonne Env.step at 125 Hz with a torque-driven MuJoCo backend.
This task runs only in simulation. No writes to the shared Lab installation."""
import numpy as np, os, torch
from rig import configure,ctrl
from task import Task
from sorbonne import mj
from matrix import profiles
class Coupled:
    def __init__(self,p,profile):
        self.p=p
        self.task=Task(False,width=.0285)
        self.e=e=self.task.e
        self.task.reset()
        from limits import joint_limits
        self.a=joint_limits(profile[3])
        e.controller.guard.tcp_limit=profile[1]
        assert e.policy_hz==125 and not e.command_delay
        self.k=0
        self.calls=0
        b=e.scene.backend
        owners={b.m.geom(i).name:o for i,o in enumerate(b.owner)}
        b.m=p.m;b.d=p.d
        b.owner=[owners[p.m.geom(i).name] for i in range(p.m.ngeom)]
        b.advance=self.advance
        self.b=b
        self.blocked=0
        self.reasons={}
        self.pinched=0
        self.when=0.
        assert np.max(abs(e.controller.x[:6]-p.q))<1e-6
    def advance(self,n,frames):
        # The stock replay backend overwrites link poses. Here the six actuators
        # track the Lab Controller output using four coupled 2 ms solver ticks.
        assert n==1 and 0<=self.k<4
        if not self.k:self.iterator=self.p.solver_ticks(self.e.controller.x[:6])
        self.when=next(self.iterator)
        self.k+=1
        return self.b.state()
    def step(self,goal):
        self.k=0
        ctrl.ACC[:6]=self.a
        o=self.e.step(goal,.0285)
        self.calls+=1
        self.pinched+=self.e.scene.pinched
        assert self.k==4 and abs(self.p.d.time-o['time'])<1e-7
        if o['motion_blocked']:
            self.blocked+=1
            r=str(self.e.controller.why)
            self.reasons[r]=self.reasons.get(r,0)+1
        self.plan=o['q']
        self.rate=o['dq']
        return self.when
    def close(self):
        self.task.close()
def attach(w):
    configure()
    w.envs={}
    w.plan=np.zeros((w.n,6),np.float32)
    w.rate=w.plan.copy()
def step(w,i,p,goal):
    if i not in w.envs:w.envs[i]=Coupled(p,profiles[i//(w.n//len(profiles))])
    s=w.envs[i]
    when=s.step(goal)
    w.plan[i]=s.plan
    w.rate[i]=s.rate
    return when
def report(w,out):
    import json
    a={}
    for i,s in w.envs.items():
        a[int(i)]=dict(ticks=s.calls,blocked=s.blocked,why=s.reasons,pinched=int(s.pinched),contacts=len(s.p.impacts))
        s.close()
    with open(out+'-lab.json','w') as f:json.dump(a,f,indent=2)
