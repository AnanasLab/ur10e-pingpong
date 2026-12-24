"""PingWarm simulation branch. The contact solver supplies physics and metrics only."""
from entry_gate import bootstrap
import math
from matrix import repeat
import torch as t
import stroke as st
from grip import mount,face
from arm import Arm, D, mv
from camera import Cameras, estimate, dot

E_RANGE=(.58,.90)
def central(u):
    # Piecewise uniform quantiles. Preserve the same RNG consumption.
    return (.58 + .70*u - (11/30)*(u-.10).relu() - (7/30)*(u-.25).relu()
               + (7/30)*(u-.75).relu() + (2/3)*(u-.90).relu()).clamp(*E_RANGE)
def edge_loss(e,u):
    return t.minimum(.13*u,1.-E_RANGE[0]/e)
MU_RANGE=(.20,.55)
ACC_RANGE=(3.,3.)
def disk(angle,area,r):
    a=2*math.pi*angle
    return t.cat([t.cos(a),t.sin(a)],1)*(r*t.sqrt(area))

def norm(x):
    return dot(x,x).clamp(min=1e-14).sqrt()

def bounce(approach,local,spin,n,off,pr):
    rel=approach-local
    vn=dot(rel,n)
    # Gradual reduction near the edge. Central restitution and edge loss sampled separately.
    edge=((norm(off)-.045)/.030).clamp(0,1)
    e=(pr[:,0:1]*(1-edge*pr[:,3:4]))
    impulse=(-(1+e)*vn).clamp(min=0)
    slip=rel-vn*n-.020*t.cross(spin,n,dim=1)
    # Tangential restitution of a hollow sphere, with Coulomb cap.
    jt=-slip*t.minimum(pr[:,2:3]*impulse/norm(slip),.4*(1+pr[:,4:5]))
    return approach+n*impulse+jt, spin-75*t.cross(n,jt,dim=1)

class Fast:
    def __init__(self,n,device='cuda',blackout=False):
        self.blackout=blackout
        self.phase=t.arange(n,device=device)[:,None]%32
        self.n=n
        self.device=device
        self.arm=Arm(n,device)
        from smooth import Loads
        self.loads=Loads(self.arm)
        self.penalty=0.
        self.jerk_weight=0.
        self.cam=Cameras(device)
        self.g=t.tensor([0.,0.,-9.81],device=device)
        self.initial=t.zeros(1,2,device=device)
        self.use_planned_reset=True
        self.mode='up'
        self.running=t.zeros(n,1,dtype=t.bool,device=device)
        def arr(k=1):
            return t.zeros(n,k,device=device)
        self.tick=arr()
        self.plan=self.initial.expand(n,-1).clone()
        self.track=arr(11)
        self.body=arr(9)
        self.grip=arr(12)
        self.params=arr(18)
        self.obs=arr(st.WIDTH)
        self.history=t.zeros(n,26,5,device=device)
        self.history[:,:,4]=float('inf')
        self.peak=arr()
        self.begin=arr()-10
        self.sample(self.tick==0)
        self.empty=self.observe(self.arm.fk(self.arm.q),self.arm.fk(self.arm.planq),arr(6),self.tick)
        self.obs.zero_()

    def sample(self,done):
        gen=t.rand(self.n,19,device=self.device)
        r=gen.split(1,1)
        body=t.cat([disk(r[0],r[1],.024),.44+.06*r[2],disk(r[3],r[4],.135),
                    .13*(r[5]-.5),disk(r[6],r[7],5),r[7]*0],1)
        # A quarter of episodes use the lab's no-drag setting.
        e=central(r[8])
        params=t.cat([e,(.06+.10*r[9])*(r[10]>.25),
                     MU_RANGE[0]+(MU_RANGE[1]-MU_RANGE[0])*r[11],edge_loss(e,r[12]),-.25+.45*r[13],
                     2*r[14]-1,self.cam.delay+.03*(gen[:,15:18]-.5),
                     t.randn(self.n,6,device=self.device)*.45,
                     t.randn(self.n,3,device=self.device)*.0015],1)
        # Independent acceleration per episode, shared by the reference and the delayed servo.
        # gen[:,18] used to be drawn and discarded. Keep all the older random streams.
        lo,hi=ACC_RANGE

        self.params.copy_(t.where(done,params,self.params))
        self.body.copy_(t.where(done,body,self.body))
        perturb=mount(t.rand(self.n,7,device=self.device))
        if hasattr(self,'sampling'):
            self.sampling(r,params,body,perturb)
            self.params.copy_(t.where(done,params,self.params))
            self.body.copy_(t.where(done,body,self.body))
        self.grip.copy_(t.where(done,perturb,self.grip))
        self.arm.response.sample(done,self.params[:,5:6])

    def observe(self,F,ref,action,now):
        return st.observation(F[0],st.basis(F[5]),mv(F[2],self.arm.dq)[:,:3],ref[0],
            mv(ref[2],self.arm.planv)[:,:3],self.track,self.plan,now,action)

    def step(self,action):
        a=action.tanh().masked_fill(~self.running,0.)
        x,v,w=self.body.split(3,1)
        pr=self.params
        F=self.arm.fk(self.arm.q)
        ref=self.arm.fk(self.arm.planq)
        now=self.tick*.016
        peak=self.peak
        start=self.begin
        bad=now<0
        change=(a-self.obs[:,-6:]).square().sum(1,True)
        reward=-.001*change-.00035*a.square().sum(1,True)
        self.diag=t.zeros(len(x),8,device=x.device)
        self.uptick=now*0.
        completed=now<0
        hit=now<0
        apex=now*0
        # Same held command over both 8 ms ticks as PingBridge.
        command=st.command(F[0],st.basis(F[5]),ref[0],self.track,self.plan,now,a,self.arm.gain)
        command[:,3:]-=self.arm.normal_per_z*self.arm.pivot
        rest_command=t.cat((t.zeros_like(ref[0]),ref[1][:,:2]),1)
        command=t.where(self.running,command,rest_command)
        for sub in range(2):
            at=now+D*sub
            p,f=face(F,self.grip)
            lag=pr[:,5:6]
            old=F; newq=self.arm.planq.clone()
            F,ref=self.arm.advance(F,ref,command,at,lag)
            self.loads.advance(F,self.arm.dq,sub)
            if hasattr(self, 'dynamics'):
                self.dynamics(old,F,self.arm)
            q,n=face(F,self.grip)
            if sub==0 and hasattr(self,'hold_until'):
                frozen=(self.tick<self.hold_until)
                hold_body=self.body.clone()
            if hasattr(self,'native'):
                p,f,x,v,w,q,n,c,tau=self.native.advance(self.arm.q,F)
                contact=c>0
                # A non-contact crossing can precede a solver impact by one 2 ms tick.
                # Terminate on drop instead of evaluating an analytic contact here.
                crossing=contact
                off=x-q-.02*n
                rho=norm(off)
                relative=(q-p)/D-n*dot((n-f)/D,off)
                out=v
            else:
                acc=self.g-pr[:,1:2]*norm(v)*v
                end=x+D*(v+.5*D*acc)
                dist=dot(x-p,f)-.020
                dist2=dot(end-q,n)-.020
                crossing=(dist>0)&(dist2<=0)
                tau=(dist/(dist-dist2).clamp(min=1e-7)).clip(0.,1.)*D
                point=x+tau*(v+.5*tau*acc)
                off=point-(p+(q-p)*(tau/D))-.02*n
                rho=norm(off)
                contact=crossing&(rho<.075)
                relative=(q-p)/D-n*dot((n-f)/D,off)
                incoming=v+tau*acc
                out,spin=bounce(incoming,relative,w,n,off,pr)
                rest=D-tau
                after=self.g-pr[:,1:2]*norm(out)*out
                v=t.where(contact,out+rest*after,v+D*acc)
                x=t.where(contact,point+rest*(out+.5*rest*after)+.00001*n,end)
                w=t.where(contact,spin,w)
            if hasattr(self,'hold_until'):
                x,v,w=t.where(frozen,hold_body,t.cat([x,v,w],1)).split(3,1)
            diag=t.cat((q[:,2:3],n[:,:2],off[:,:2],out[:,:3],at+tau-self.plan[:,:1]),1)
            if sub==0:self.impact=t.zeros_like(diag)
            self.impact=t.where(contact,diag,self.impact)
            prior=start>=0
            if sub==0:
                self.touch=contact.clone()
                self.location=t.where(contact,rho,0.)
            else:
                self.touch=self.touch|contact
                self.location=t.where(contact,rho,self.location)
            flight=contact&prior&(at+tau-start>=.20)
            apex=t.where(flight,peak,apex)
            completed=completed|flight
            hit=hit|contact
            score=(peak/.30).clamp(0.,1.)
            if hasattr(self,"height_tracking"):
                reward=reward+self.height_tracking*flight.float()*t.exp(-((peak-.30)/.035)**2)
            reward=reward+flight.float()*(.7+2.*score+.65*t.exp(-(rho/.04)**2))
            # Reward energy added at controlled contacts, never use a contact signal in observations.
            reward=reward+.50*flight.float()*(dot(relative,n)/.08).clamp(-1.,1.)
            reward=reward+(contact&~prior).float()*.25
            peak=t.where(contact,0.,t.maximum(peak,x[:,2:3]-q[:,2:3]-.020))
            start=t.where(contact,at+tau,start)
            # Measure compatibility with the deployed program independently of free simulation.
            servo=self.arm
            stats=t.cat([norm((F[4]+F[0]-(old[4]+old[0]))/D),
                         servo.dq.abs().amax(1,True), D*norm(servo.planv),
                         (servo.planq-servo.q0).abs().amax(1,True),
                         (servo.planq-servo.q).abs().amax(1,True),
                         norm(servo.planq-servo.q),relative[:,2:3],(servo.planq-servo.q+newq-servo.planq).abs().amax(1,True)],1)
            self.diag=t.maximum(self.diag,stats)
            self.uptick=t.where(flight,dot(relative,n),self.uptick)
            bad=bad|(crossing&~contact)|(contact&prior&~flight)|(x[:,2:3]<-.065)|(norm(q[:,:2])>.20)
        now=now+.016
        self.did_start=self.running.clone()
        done=bad|(self.tick>=3999)
        reward=reward-bad.float()*.9
        self.body.copy_(t.cat([x,v,w],1))
        self.peak.copy_(t.where(done,0.,peak))
        self.begin.copy_(t.where(done,-10.,start))
        # Only delivered pairs can enter the predictor. No unmasked XYZ path.
        T=t.cat([F[3][:,None],self.cam.T[None,1:,:3].expand(self.n,-1,-1,-1)],1)
        uv,vis=self.cam.project(x,T)
        if hasattr(self,'blind_until'):
            vis=vis&(self.tick>=self.blind_until)
        err=repeat(t.randn_like(uv))*self.cam.sigma+pr[:,9:15].reshape(-1,3,2)+.25*repeat(t.randn_like(uv))
        frame=(self.tick+1)*24//25>self.tick*24//25
        seen=vis&(repeat(t.rand_like(uv[:,:,0]))>.025)&frame
        if self.blackout:
            seen=seen&((self.tick+self.phase)%32>=8)
        delivery=now+pr[:,6:9]+.00946558+.05*(repeat(t.rand_like(uv[:,:,0]))-.5)
        ts=now+pr[:,15:18]+.0005*repeat(t.randn_like(delivery))
        if hasattr(getattr(self,"native",None),"reader"):
            uv,seen=self.native.reader.read(self.native,frame)
            err=0.
        packet=self.cam.pair(uv+err,seen,T,ts,delivery)
        self.packet=packet
        hist=t.cat([packet[:,None],self.history[:,:-1]],1)
        clear=done|(self.running&(self.tick+1==t.ceil(self.plan[:,:1]/.016)))
        if hasattr(self,'log_contact'):
            self.log_contact(self.plan[:,:1],now,hit,start,done)
        hist[:,:,4].masked_fill_(clear,float('inf'))
        if self.mode=='legacy':
            values=estimate(hist,now)
            self.launch=self.up_launch=t.zeros_like(self.running)
        else:
            values,self.launch,self.up_launch=bootstrap(hist,now,self.running,self.mode)
            self.running|=self.launch
        self.history.copy_(hist)
        ok,pred,vel,dest,eta,age,count=values
        track=t.cat([pred,vel,dest,eta,age,ok.float()],1)
        self.track.copy_(t.where(ok,track,0.))
        plan=st.timing(self.plan,ok,vel[:,2:3],eta,now)
        self.plan.copy_(t.where(done,self.initial,plan))
        obs=self.observe(F,ref,a,now)
        self.obs.copy_(t.where(done,self.empty,obs))
        self.running.masked_fill_(done,False)
        self.obs.masked_fill_(~self.running,0.)
        self.tick.copy_(t.where(done,0.,self.tick+1))
        self.cost=self.loads.cost()*self.did_start.float()
        self.jcost=self.loads.stats[:,:,4].mean(1,True)*(1./50**2)*self.did_start.float()
        reward=reward-self.penalty*self.cost-self.jerk_weight*self.jcost
        self.loads.reset(done)
        self.arm.reset(done)
        self.sample(done)
        return self.obs,reward,done.float(),completed.float(),apex,ok.float()
