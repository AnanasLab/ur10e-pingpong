"""Sim-only sampled acceleration servo. Inputs stay fixed for an episode."""
import json
from pathlib import Path
import torch as t
cal=json.loads(Path(__file__).with_name('servo.json').read_text())
class Response:
    def __init__(self,arm):
        self.q0=arm.q0
        self.rel=t.zeros_like(arm.q)
        self.delayline=self.rel[:,None].expand(-1,4,-1).clone()
        self.params=arm.q.new_ones((len(arm.q),2))
        self.mix=arm.q.new_zeros((len(arm.q),4,4))
        self.modes='fixed'
        self.factor=1.
        self.damping=1.
        self.ticks=arm.q.new_tensor([1.,.75,.50,.25])
        self.taps=arm.q.new_tensor([0.,1.,2.,3.])
    def sample(self,done,jitter):
        # GPU draws are paired across treatments. Keep the CPU Lab sensor RNG unchanged.
        if done.is_cuda or self.modes=='random':
            u,x,z=t.rand(len(done),3,device=done.device).split(1,1)
        else:
            x=z=jitter
        if self.modes=='random':
            # 25% nominal, 25% lower tail, 50% uniform. Existing per-episode
            # timing uncertainty is present for every group, also for the control.
            band=t.where(u<.25,1.,t.where(u<.5,.78+.07*x,.78+.34*x))
            damping=t.where(u<.25,1.,.92+.16*z)
        else:
            band=t.full_like(x,self.factor)
            damping=t.full_like(z,self.damping)
        self.params.copy_(t.where(done,t.cat((band,damping),1),self.params))
        age=self.ticks+(cal['delay_steps']+jitter).clamp_min(0.)
        weights=(1.-(age[:,:,None]-self.taps).abs()).clamp_min(0.)
        self.mix.copy_(t.where(done[:,:,None],weights,self.mix))
    def step(self,goal,dq):
        # Work relative to the zero pose to avoid roundoff in jerk near pi.
        queue=t.cat(((goal-self.q0)[:,None],self.delayline[:,:3]),1)
        self.delayline.copy_(queue)
        refs=t.bmm(self.mix,queue)
        wn=cal['wn']*self.params[:,:1]
        kp=wn.square()
        kd=2*wn*cal['zeta']*self.params[:,1:]
        p=self.rel
        for ref in refs.unbind(1):
            dq=dq+.002*(kp*(ref-p)-kd*dq)
            p=p+.002*dq
        self.rel.copy_(p)
        return p+self.q0,dq
    def reset(self,done):
        self.rel.masked_fill_(done,0.)
        self.delayline.masked_fill_(done[:,:,None],0.)
