"""Six calibrated UR joints, differential IK, delayed targets and a velocity servo."""

from pathlib import Path
import json
import torch as t

D = 0.008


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
        self.queue[:, :, 6] = 100.0
        self.sign = t.tensor([1.0, -1.0], device=device)
        self.maxspeed = t.zeros(n, 1, device=device)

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
        return tip - self.zero, -R[:, :, 1], J, camera, tcp - tip

    def goal(self, q, dq, F, target, beat):
        J = F[2]
        v = mv(J, dq)
        delta = (target[:, :2] - v[:, :2]).clamp(-0.85 * D, 0.85 * D)
        cmd = t.cat([v[:, :2] + delta, beat * target[:, 2:3], v[:, 3:5], v[:, 5:6] * 0], 1)
        acc = (121 * (F[1][:, :2] - target[:, 3:5]).flip(1) * self.sign - 16 * v[:, 3:5]).clamp(
            -1.8, 1.8
        )
        angular = t.cat([v[:, :3] * 0, acc * D, v[:, 5:6] * 0], 1)
        X, info = t.linalg.solve_ex(J, t.stack((cmd, angular), 2), check_errors=False)
        base, dv = X.unbind(-1)
        room = dq - base + t.where(dv >= 0, 2.99 * D, -2.99 * D)
        weights = t.where(dv.abs() > 1e-10, room / dv, 1.0).amin(1, keepdim=True).clamp(0, 1)
        u = base + weights * dv
        speed = peak(u)
        ticks = (speed / (2 * D)).ceil().clamp(1, 100)
        dist = ticks * D * (speed - (ticks - 1) * D)
        goal = q + u * (dist / speed.clamp(min=1e-13))
        return t.where(
            (info[:, None] == 0) & t.isfinite(goal).all(1, True) & (speed < 5.0), goal, q
        )

    def servo(self, q, dq, goal, F):
        err = goal - q
        d = peak(err)
        k = ((t.sqrt(1 + 8 * d / (2 * D * D)) - 1) * 0.5).ceil().clamp(min=1)
        requested = err * ((d / (k * D) + (k - 1) * D).clamp(max=0.75) / d.clamp(min=1e-13))
        dv = requested - dq
        u = dq + dv / (peak(dv) / (0.024)).clamp(min=1)
        twist = mv(F[2], u)
        tcp = twist[:, :3] + t.cross(twist[:, 3:], F[4], dim=1)
        cap = (tcp.norm(dim=1, keepdim=True) / 0.4).clamp(min=1)
        u = u / cap
        return (q + u * D).clamp(-2 * t.pi, 2 * t.pi), u

    def advance(self, F, target, beat, now, lag):
        q = self.q
        dq = self.dq
        goal = self.goal(q, dq, F, target, beat)
        packet = t.cat([goal, now + lag], 1)
        queue = t.cat([packet[:, None], self.queue[:, :-1]], 1)
        ready = queue[:, :, 6] <= now + 1.0e-6
        index = ready.float().argmax(1, keepdim=True)
        aim = queue[:, :, :6].gather(1, index[:, :, None].expand(-1, 1, 6)).squeeze(1)
        new, u = self.servo(q, dq, t.where(ready.any(1, True), aim, q), F)
        self.q.copy_(new)
        self.dq.copy_(u)
        self.queue.copy_(queue)
        return self.fk(new)

    def reset(self, done):
        self.q.copy_(t.where(done, self.q0, self.q))
        self.dq.masked_fill_(done, 0.0)
        self.queue[:, :, 6].masked_fill_(done, 100.0)

    def extra(self):
        return t.cat([(self.q - self.q0) * 4, self.dq * 2], 1)


def verify(device="cpu"):
    t.backends.cuda.matmul.allow_tf32 = False
    import numpy as np

    with np.load("arm_reference.npz") as a:
        ref = {k: t.tensor(v, device=device, dtype=t.float32) for k, v in a.items()}
    n = len(ref["q"])
    r = Arm(n, device)
    F = r.fk(ref["q"])
    from fast import rhythm

    g = r.goal(ref["q"], ref["dq"], F, ref["A"], rhythm(ref["step"][:, None]))
    _, vel = r.servo(ref["q"], ref["dq"], ref["goal"], F)
    T = ref["T"][:, :3].clone()
    T[:, :, 3] -= r.zero
    tests = dict(
        p=F[0] - ref["p"],
        n=F[1] - ref["n"],
        J=F[2] - ref["J"],
        wrist=F[3] - T,
        goal=g - ref["goal"],
        servo=vel - ref["predicted"],
    )
    errors = {k: float(v.abs().max()) for k, v in tests.items()}
    print(n, device, errors, flush=True)
    assert errors["p"] < 3e-6 and errors["goal"] < 1.0e-5 and errors["servo"] < 5.0e-5
    return errors


if __name__ == "__main__":
    import sys

    verify(sys.argv[1] if len(sys.argv) > 1 else "cpu")
