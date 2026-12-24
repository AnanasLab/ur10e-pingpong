"""Log reference and kinematic response, outside the policy. Samples are 8 ms apart."""
import torch as t
from arm import D
class Diagnostics:
    def __init__(self,env,alive):
        self.alive=alive
        self.peaks=t.zeros(env.n,16,device=env.device)
        self.v=t.zeros_like(env.arm.dq)
        self.plan=t.zeros_like(env.arm.dq)
        self.z=t.zeros_like(alive)
        self.history=t.zeros(env.n,10,device=env.device)
    def __call__(self,old,F,arm):
        vz=(F[0][:,2:3]-old[0][:,2:3])/D
        obs=t.cat([vz,((vz-self.z)/D).abs(),((vz-self.history[:,:1])/(10*D)).abs(),
                   ((arm.planv-self.plan)/D).abs(),((arm.dq-self.v)/D).abs(),
                   F[1][:,:2].norm(dim=1,keepdim=True)],1)
        self.peaks=t.maximum(self.peaks,self.alive*obs)
        self.v.copy_(arm.dq)
        self.plan.copy_(arm.planv)
        self.history=t.cat([self.history[:,1:],vz],1)
        self.z=vz
