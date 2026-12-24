"""Six calibrated UR joints, differential IK, delayed targets and a velocity servo."""

from pathlib import Path
import json
import torch as t
import stroke as st
from matrix import profiles,G

D = 0.008
TCP_CAP=.080
JOINT_CAP=.75

def peak(x):
    return x.abs().amax(1, keepdim=True)


def mv(A, x):
    return t.bmm(A, x[:, :, None]).squeeze(-1)


class Arm:
    def __init__(self, n, device):
        cfg = json.loads(Path(__file__).with_name("arm.json").read_text())

        def make(k):
            return t.tensor(cfg[k], device=device, dtype=t.float32)

        self.L = make("links")
        self.q0 = make("q")
        self.zero = make("zero")
        self.off = make("offset")
        self.wrist = make("wrist")
        self.axes = make("axes")
        x, y, z = self.axes.unbind(1)
        o = x * 0
        S = t.stack((o, -z, y, z, o, -x, -y, x, o), 1).reshape(6, 3, 3)
        self.fixed = self.L[1:7, :3, :3]
        self.sn = self.fixed @ S
        self.cs = self.sn @ S
        self.q = self.q0.expand(n, -1).clone()
        self.dq = t.zeros_like(self.q)
        drive=json.loads(Path(__file__).with_name("drive.json").read_text())
        assert drive["dt"] == D
        w=t.tensor(drive['weights'],device=device,dtype=t.float32)
        k=max(i+1 for i,x in enumerate(drive['weights']) if x>0)
        self.w=w[:k][None,:,None]
        self.queue=self.q[:,None].expand(-1,k+1,-1).clone()
        self.sign = t.tensor([1.0, -1.0], device=device)
        knobs=t.tensor([a[1:] for a in profiles],device=device,dtype=t.float32).repeat_interleave(n//G,dim=0)
        self.tcp,self.scale,self.limit,beta,self.gain,self.pivot=knobs.split(1,1)
        from limits import joint_limits
        self.joint_acc=knobs.new_tensor([joint_limits(p[3]) for p in profiles]).repeat_interleave(n//G,dim=0)
        # World horizontal components of wrist-1 axis in the indexed pose.
        self.twist_per_z=-beta*t.tensor([[.992076,-.125525]],device=device)
        self.normal_per_z=self.twist_per_z.flip(1)*self.sign
        from servo_branch import Response
        self.response=Response(self)
        self.planq=self.q.clone()
        self.planv=self.dq.clone()

    def fk(self, q):
        a = q[:, :, None, None]
        rots = self.fixed + t.sin(a) * self.sn + (1 - t.cos(a)) * self.cs
        R = self.L[0, :3, :3].expand(len(q), -1, -1)
        p = self.L[0, :3, 3].expand(len(q), -1)
        axes = []
        rotations = []
        org = []
        for j in range(6):
            p = p + R @ self.L[j + 1, :3, 3]
            R = t.bmm(R, rots[:, j])
            axes.append(R @ self.axes[j])
            org.append(p)
            rotations.append(R)
        p = p + R @ self.L[7, :3, 3]
        R = R @ self.L[7, :3, :3]
        tip = p + R @ self.off
        tcp = p + R @ self.L[8, :3, 3]
        A = t.stack(axes, 1)
        J = t.cat([t.cross(A, tip[:, None] - t.stack(org, 1), dim=-1), A], 2).transpose(1, 2)
        camera = t.cat(
            [R @ self.wrist[:3, :3], (p + R @ self.wrist[:3, 3] - self.zero)[:, :, None]], 2
        )
        return tip - self.zero, -R[:, :, 1], J, camera, tcp - tip, R, t.stack(rotations,1),t.stack(org,1)

    def goal(self, q, dq, F, target):
        J=F[2]
        v=mv(J,dq)
        delta=target[:,:3]-v[:,:3]
        inc=t.cat([delta[:,:2].clamp(-.0068,.0068),delta[:,2:3].clamp(-D*getattr(self,"rise",st.RISE),D*getattr(self,"rise",st.RISE))],1)
        # Separate the roll required by vertical travel from policy tilt corrections.
        # Baseline (beta=0) is the original planner. At z=0 the extra tilt is zero.
        residual=F[1][:,:2]-target[:,3:]-self.normal_per_z*F[0][:,2:3]
        omega=v[:,3:5]-self.twist_per_z*v[:,2:3]
        acc=(121*residual.flip(1)*self.sign-16*omega).clamp(-1.8,1.8)
        cmd=t.cat([v[:,:3]+inc,v[:,3:5]+D*acc+self.twist_per_z*inc[:,2:3],v[:,5:6]*0],1)
        u,info=t.linalg.solve_ex(J,cmd,check_errors=False)
        raw=peak(u)
        scale=t.maximum(raw/.14,u.norm(dim=1,keepdim=True)/.24)
        scale=(scale/self.scale).clamp_min(1.)
        u=u/scale
        speed=peak(u)
        ticks=(speed/(2*D)).ceil().clamp(1,100)
        dist=ticks*D*(speed-(ticks-1)*D)
        goal=q+u*(dist/speed.clamp(min=1.e-13))
        return t.where((info[:,None]==0)&t.isfinite(goal).all(1,True)&(raw<5.),goal,q)

    def servo(self, q, dq, goal, F):
        err = goal - q
        d = peak(err)
        k = ((t.sqrt(1 + 8 * d / (2 * D * D)) - 1) * 0.5).ceil().clamp(min=1)
        requested = err * ((d / (k * D) + (k - 1) * D).clamp(max=JOINT_CAP) / d.clamp(min=1e-13))
        dv = requested - dq
        u = dq + dv / (peak(dv / (D*self.joint_acc))).clamp(min=1)
        # Interpolate from the same discrete brake step as the live controller.
        # Endpoint TCP velocity at current pose approximates the C++ path test.
        def tcp(v):
            twist=mv(F[2],v)
            return twist[:,:3]+t.cross(twist[:,3:],F[4],dim=1)
        low=dq*(1.-2*D/peak(dq).clamp_min(1e-9)).clamp_min(0.)
        a=tcp(low)
        b=tcp(u)-a
        bb=(b*b).sum(1,True).clamp_min(1.e-16)
        ab=(a*b).sum(1,True)
        c=(a*a).sum(1,True)-self.tcp**2
        w=((-ab+(ab*ab-bb*c).clamp_min(0.).sqrt())/bb).clamp(0.,1.)
        u=t.where(2*ab+bb+c>0,low+w*(u-low),u)
        return q+u*D,u

    def advance(self, F, ref, target, now, lag):
        goal=self.goal(self.planq,self.planv,ref,target)
        if hasattr(self,'worlds') and hasattr(self.worlds,'envs'):
            q,v=self.worlds.move(goal.numpy())
            self.q.copy_(q);self.dq.copy_(v)
            self.planq.copy_(t.from_numpy(self.worlds.plan))
            self.planv.copy_(t.from_numpy(self.worlds.rate))
            return self.fk(self.q),self.fk(self.planq)
        nq,nv=self.servo(self.planq,self.planv,goal,ref)
        self.planq.copy_(nq)
        self.planv.copy_(nv)
        if hasattr(self,'worlds'):
            q,v=self.worlds.move(nq.numpy())
            self.q.copy_(q)
            self.dq.copy_(v)
            return self.fk(self.q),self.fk(nq)
        if self.response.modes!='fir':
            new,vel=self.response.step(nq,self.dq)
            self.q.copy_(new);self.dq.copy_(vel)
            return self.fk(new),self.fk(nq)
        queue=t.cat((nq[:,None],self.queue[:,:-1]),1)
        self.queue.copy_(queue)
        # Jitter +/- one sample around fitted filter. No delayed future commands.
        no_shift=(queue[:,:-1]*self.w).sum(1)
        later=(queue[:,1:]*self.w).sum(1)
        earlier=(queue[:,:-2]*self.w[:,1:]).sum(1)
        new=no_shift+lag.clamp_min(0.)*(later-no_shift)+(-lag).clamp_min(0.)*(earlier-no_shift)
        self.dq.copy_((new-self.q)/D)
        self.q.copy_(new)
        return self.fk(new),self.fk(nq)

    def reset(self, done):
        self.q.copy_(t.where(done,self.q0,self.q))
        self.planq.copy_(t.where(done,self.q0,self.planq))
        self.planv.masked_fill_(done,0.)
        self.dq.masked_fill_(done,0.)
        self.response.reset(done)
        self.queue.copy_(t.where(done[:,:,None],self.q0,self.queue))
