"""Vectorized paddle proxy for pretraining. SI. Does not implement arm IK or motor dynamics."""

import math
from arm import Arm
import torch as t
from camera import Cameras, estimate, dot

D = 0.008


def disk(u, v, r):
    theta = 2 * math.pi * u
    return t.cat([t.cos(theta), t.sin(theta)], 1) * (r * t.sqrt(v))


def norm(x):
    return t.sqrt(dot(x, x).clamp(min=1e-15))


def vec(x, y):
    return t.cat([x, y], -1)


def rhythm(j):
    k = j % 32
    return t.where(j <= 4, -j, t.where(k < 16, k - 8, 24 - k)) * D


class Fast:
    # Interface steps 16 ms, two low-level ticks, 60 synchronized exposures per simulated second.
    def __init__(self, n, device="cuda", lo=0.3, hi=0.5, kind="projection", drag=True, kin=False):
        self.arm = Arm(n, device) if kin else None
        self.n = n
        self.device = device
        self.lo = lo
        self.hi = hi
        self.kind = kind
        self.drag = drag
        self.cam = Cameras(device)
        self.g = t.tensor([0.0, 0.0, -9.81], device=device)
        self.zero = t.zeros(n, 1, device=device)
        self.index = t.arange(8, device=device)[None, :]
        self.history = t.zeros(n, 26, 5, device=device)
        self.history[:, :, 4] = 100.0
        self.commands = t.zeros(n, 8, 7, device=device)
        self.commands[:, :, 5:] = 100.0
        self.clock = self.zero.clone()
        self.hits = self.zero.clone()
        self.obs = t.zeros(n, 40 if kin else 28, device=device)
        self.obs[:, 20] = 1
        self.obs[:, 27] = 1
        self.aim = t.zeros(n, 4, device=device)
        self.body = t.zeros(n, 19, device=device)
        self.params = t.zeros(n, 20, device=device)
        self.resample(t.ones(n, 1, dtype=t.bool, device=device))

    def resample(self, done):
        rand = t.rand(self.n, 21, device=self.device)
        r = rand.split(1, dim=1)
        pos = vec(disk(r[0], r[1], 0.024), self.lo + (self.hi - self.lo) * r[2])
        vel = vec(disk(r[3], r[4], 0.135), 0.13 * (r[5] - 0.5))
        spin = vec(disk(r[6], r[7], 5), self.zero)
        state = t.cat([pos, vel, spin, self.body[:, 9:] * 0], 1)
        # Correlated camera biases and clocks are fixed over an episode.
        params = t.cat(
            [
                0.75 + 0.15 * r[8],
                0.06 + 0.10 * r[9] if self.drag else self.zero,
                0.20 + 0.22 * r[10],
                0.054 + 0.008 * t.floor(r[11] * 5),
                self.cam.delay + 0.03 * (rand[:, 12:15] - 0.5),
                t.randn(self.n, 6, device=self.device) * 0.45,
                t.randn(self.n, 3, device=self.device) * 0.0015,
                0.92 + 0.16 * r[15],
                0.88 + 0.24 * r[16],
                0.90 + 0.20 * r[17],
                r[18],
            ],
            1,
        )
        self.params.copy_(t.where(done, params, self.params))
        self.body.copy_(t.where(done, state, self.body))

    def step(self, action):
        # The only ball-dependent input to control is the previously delivered track.
        a = action.tanh()
        x, v, w, p, u, tilt, omega = self.body.split([3, 3, 3, 3, 3, 2, 2], dim=1)
        pr = self.params
        target = t.cat(
            [
                self.aim[:, :2] + a[:, :2] * 0.04,
                1.45 + a[:, 2:3] * 0.16,
                self.aim[:, 2:] + a[:, 3:] * 0.025,
            ],
            1,
        )
        tick = self.clock
        hit = self.zero.bool()
        miss = hit
        reward = -0.002 * (a - self.obs[:, 21:26]).square().sum(1, True)
        queue = self.commands
        if self.arm:
            F = self.arm.fk(self.arm.q)
        for sub in (0, 1):
            j = 2 * tick + sub
            dt = j * D
            lag = pr[:, 3:4] + (t.floor(t.rand_like(dt) * 3) - 1) * D
            if self.arm:
                F = self.arm.advance(F, target, rhythm(j + 1), dt, lag)
                pnew, n = F[:2]
                unew = (pnew - p) / D
                omega = (n[:, :2] - tilt) / D
                tilt = n[:, :2]
            else:
                packet = t.cat([target, dt + lag, j + 1], 1)
                queue = t.cat([packet[:, None], queue[:, :-1]], 1)
                idx = (queue[:, :, 5] <= dt + 1e-6).float().argmax(1, keepdim=True)
                cmd = queue.gather(1, idx[:, :, None].expand(-1, 1, 7)).squeeze(1)
                cmd = cmd * (cmd[:, 5:6] <= dt + 1e-6)
                # Limit lateral acceleration, vertical velocity and angular acceleration.
                uxy = u[:, :2] + (cmd[:, :2] - u[:, :2]).clamp(-0.85 * D, 0.85 * D) * pr[:, 16:17]
                uz = u[:, 2:3] + (
                    cmd[:, 2:3] * rhythm(cmd[:, 6:7]) - u[:, 2:3] - 0.8 * p[:, 2:3]
                ).clamp(-1.55 * D, 1.55 * D)
                unew = vec(uxy, uz).clamp(-0.21, 0.21)
                omega = (
                    omega
                    + D * ((cmd[:, 3:5] - tilt) * 121 - 16 * omega).clamp(-1.8, 1.8) * pr[:, 17:18]
                )
                tilt = (tilt + D * omega).clamp(-0.105, 0.105)
                n = vec(tilt, t.ones_like(dt))
                n = n / norm(n)
                pnew = p + 0.5 * D * (u + unew)
            # Swept contact with a moving finite face and a hollow sphere.
            acc = self.g - pr[:, 1:2] * norm(v) * v
            end = x + D * (v + 0.5 * D * acc)
            dist = dot(x - p, n) - 0.020
            dist2 = dot(end - pnew, n) - 0.020
            crosses = (dist > 0) & (dist2 <= 0)
            tau = (dist / (dist - dist2).clamp(min=1e-6)).clamp(0.0, 1.0) * D
            at = x + tau * (v + 0.5 * tau * acc)
            off = at - (p + u * tau) - 0.020 * n
            rho = norm(off)
            contact = crosses & (rho < 0.075)
            miss = miss | (crosses & ~contact)
            approach = v + tau * acc
            local = unew + vec(t.zeros_like(omega), -dot(omega, off[:, :2]))
            rel = approach - local
            normal = dot(rel, n)
            e = pr[:, 0:1] * t.where(rho < 0.054, 1.0, pr[:, 18:19].clamp(max=1.0))
            imp = (-(1 + e) * normal).clamp(min=0)
            slip = rel - normal * n - 0.020 * t.cross(w, n, dim=1)
            jt = -slip * t.minimum(pr[:, 2:3] * imp / norm(slip), t.full_like(imp, 0.4))
            out = approach + n * imp + jt
            if getattr(self, "trace", None) is not None:
                self.trace(contact, rho, imp, slip, normal, out, local, e, pr, n, approach, j)
            rest = D - tau
            w = t.where(contact, w - 75 * t.cross(n, jt, dim=1), w)
            v = t.where(contact, out + rest * acc, v + D * acc)
            x = t.where(contact, at + rest * (out + 0.5 * rest * acc) + 0.00001 * n, end)
            p = pnew
            u = unew
            height = out[:, 2:3].clamp(min=0).square() / 19.62
            # Reward one distinct rebound, its centering and outgoing apex.
            valid = contact & (out[:, 2:3] > 0.85)
            miss = miss | (contact & ~valid)
            score = (
                1.0
                + 0.7 * t.exp(-(rho / 0.035).square())
                + 0.8 * t.exp(-((height - 0.30) / 0.09).square())
                - 0.5 * norm(out[:, :2]).clamp(max=1.0)
            )
            reward = reward + t.where(valid, score, 0.0)
            hit = hit | valid
        now = (tick + 1) * 0.016
        done = miss | (x[:, 2:3] < -0.045) | (norm(p[:, :2]) > 0.20) | (tick >= 624)
        reward = reward - done.float() * 0.75
        self.body.copy_(t.cat([x, v, w, p, u, tilt, omega], 1))
        # Camera model. Same random numbers and delay law even for the XYZ ablation.
        T = (
            t.cat([F[3][:, None], self.cam.T[None, 1:, :3].expand(self.n, -1, -1, -1)], 1)
            if self.arm
            else self.cam.pose(p, tilt)
        )
        uv, seen = self.cam.project(x, T)
        pert = t.randn(self.n, 3, 2, device=self.device)
        noise = pert * self.cam.sigma + pr[:, 7:13].reshape(-1, 3, 2) + 0.25 * t.randn_like(pert)
        raw_noise = t.randn_like(x) * 0.002
        has_frame = (tick + 1) * 24 // 25 > tick * 24 // 25
        seen = seen & (t.rand_like(seen, dtype=t.float32) > 0.025) & has_frame
        delivery = now + pr[:, 4:7] + 0.00946558 + 0.05 * (t.rand_like(pr[:, 4:7]) - 0.5)
        ts = now + pr[:, 13:16] + 0.0005 * t.randn_like(delivery)
        if self.kind == "xyz":
            point = t.cat(
                [
                    x + raw_noise,
                    ts.mean(1, True),
                    delivery.median(1, True).values.masked_fill(~has_frame, 100.0),
                ],
                1,
            )
        else:
            point = self.cam.pair(uv + noise, seen, T, ts, delivery)
        hist = t.cat([point[:, None], self.history[:, :-1]], 1)
        hist[:, :, 4].masked_fill_(done | hit, 100.0)
        self.history.copy_(hist)
        ok, pred, vel, dest, eta, age, count = estimate(hist, now)
        ok = ok & ~done
        speed = (5 * (dest - p[:, :2])).clamp(-0.12, 0.12)
        aim = (-0.35 * dest - 0.16 * vel[:, :2]).clamp(-0.06, 0.06)
        self.aim.copy_(t.where(ok, vec(speed, aim), 0.0))
        # Common 28D actor interface: skip six joint speeds of the full 34D controller.
        b = t.cat(
            [
                pred * 4,
                vel / 3,
                dest * 8,
                eta,
                age * 5,
                (0.45 / count.clamp(min=1).sqrt()).expand(-1, 3),
                count / 30,
                ok.float(),
            ],
            1,
        )
        phase = (tick + 1) * math.pi / 8
        obs = t.cat([t.where(ok, b, 0.0), p * 8, tilt, n[:, 2:3], a, t.sin(phase), t.cos(phase)], 1)
        if self.arm:
            self.arm.reset(done)
            obs = vec(obs, self.arm.extra())
        self.obs.copy_(t.where(done, t.zeros_like(obs), obs))
        self.obs[:, 20:21].masked_fill_(done, 1.0)
        self.obs[:, 27:28].masked_fill_(done, 1.0)
        self.clock.copy_(t.where(done, 0.0, tick + 1))
        queue[:, :, 5].masked_fill_(done, 100.0)
        self.commands.copy_(queue)
        length = self.hits + hit.float()
        self.hits.copy_(t.where(done, 0.0, length))
        self.resample(done)
        return self.obs, reward, done.float(), hit.float(), length, ok.float()
