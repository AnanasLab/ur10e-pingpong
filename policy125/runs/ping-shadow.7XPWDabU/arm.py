"""Six calibrated UR joints, differential IK, delayed targets and a velocity servo."""

from pathlib import Path
import json
import torch as t
import stroke as st

D = 0.008
TCP_CAP=.4*1.5
JOINT_CAP=.75*1.5
JOINT_ACCEL_SCALE=1.5
CMD_CONSTANT=False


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
        self.queue = t.zeros(n, 15, 7, device=device)
        self.queue[:, :, 6] = float("inf")
        self.sign = t.tensor([1.0, -1.0], device=device)
        self.limit=t.full((n,1),float(st.ACC),device=device)
        self.planq=self.q.clone()
        self.planv=self.dq.clone()

    def fk(self, q):
        a = q[:, :, None, None]
        rots = self.fixed + t.sin(a) * self.sn + (1 - t.cos(a)) * self.cs
        R = self.L[0, :3, :3].expand(len(q), -1, -1)
        p = self.L[0, :3, 3].expand(len(q), -1)
        axes = []
        org = []
        for j in range(6):
            p = p + R @ self.L[j + 1, :3, 3]
            R = t.bmm(R, rots[:, j])
            axes.append(R @ self.axes[j])
            org.append(p)
        p = p + R @ self.L[7, :3, 3]
        R = R @ self.L[7, :3, :3]
        tip = p + R @ self.off
        tcp = p + R @ self.L[8, :3, 3]
        A = t.stack(axes, 1)
        J = t.cat([t.cross(A, tip[:, None] - t.stack(org, 1), dim=-1), A], 2).transpose(1, 2)
        camera = t.cat(
            [R @ self.wrist[:3, :3], (p + R @ self.wrist[:3, 3] - self.zero)[:, :, None]], 2
        )
        return tip - self.zero, -R[:, :, 1], J, camera, tcp - tip, R

    def goal(self, q, dq, F, target):
        J=F[2]
        v=mv(J,dq)
        delta=target[:,:3]-v[:,:3]
        inc=t.cat([delta[:,:2].clamp(-.0068,.0068),delta[:,2:3].clamp(-D*st.RISE,D*st.RISE)],1)
        acc=(121*(F[1][:,:2]-target[:,3:]).flip(1)*self.sign-16*v[:,3:5]).clamp(-1.8,1.8)
        cmd=t.cat([v[:,:3]+inc,v[:,3:5]+D*acc,v[:,5:6]*0],1)
        u,info=t.linalg.solve_ex(J,cmd,check_errors=False)
        speed=peak(u)
        ticks=(speed/(2*D)).ceil().clamp(1,100)
        dist=ticks*D*(speed-(ticks-1)*D)
        goal=q+u*(dist/speed.clamp(min=1.e-13))
        return t.where((info[:,None]==0)&t.isfinite(goal).all(1,True)&(speed<5.),goal,q)

    def servo(self, q, dq, goal, F):
        err = goal - q
        d = peak(err)
        k = ((t.sqrt(1 + 8 * d / (2 * D * D)) - 1) * 0.5).ceil().clamp(min=1)
        requested = err * ((d / (k * D) + (k - 1) * D).clamp(max=JOINT_CAP) / d.clamp(min=1e-13))
        dv = requested - dq
        u = dq + dv / (peak(dv) / (D*self.limit*JOINT_ACCEL_SCALE)).clamp(min=1)
        twist = mv(F[2], u)
        tcp = twist[:, :3] + t.cross(twist[:, 3:], F[4], dim=1)
        cap = (tcp.norm(dim=1, keepdim=True) / TCP_CAP).clamp(min=1)
        u = u / cap
        return (q + u * D).clamp(-2 * t.pi, 2 * t.pi), u

    def advance(self, F, ref, target, now, lag):
        if CMD_CONSTANT: lag=lag*0+.070
        q = self.q
        dq = self.dq
        goal=self.goal(self.planq,self.planv,ref,target)
        nq,nv=self.servo(self.planq,self.planv,goal,ref)
        self.planq.copy_(nq)
        self.planv.copy_(nv)
        packet = t.cat([goal, now + lag], 1)
        queue = t.cat([packet[:, None], self.queue[:, :-1]], 1)
        ready = queue[:, :, 6] <= now + 1.0e-6
        index = ready.float().argmax(1, keepdim=True)
        aim = queue[:, :, :6].gather(1, index[:, :, None].expand(-1, 1, 6)).squeeze(1)
        new, u = self.servo(q, dq, t.where(ready.any(1, True), aim, q), F)
        self.q.copy_(new)
        self.dq.copy_(u)
        self.queue.copy_(queue)
        return self.fk(new),self.fk(nq)

    def reset(self, done):
        self.planq.copy_(t.where(done,self.q0,self.planq))
        self.planv.masked_fill_(done,0.)
        self.q.copy_(t.where(done, self.q0, self.q))
        self.dq.masked_fill_(done, 0.0)
        self.queue[:, :, 6].masked_fill_(done, float("inf"))

    def extra(self):
        return t.cat([(self.q - self.q0) * 4, self.dq * 2], 1)


