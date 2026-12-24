"""Three timestamped bearings -> 3D. Policy never receives a true ball position."""

import json
from pathlib import Path
import torch as t

ROOT = Path(__file__).parent


def dot(a, b):
    return (a * b).sum(-1, keepdim=True)


class Cameras:
    def __init__(self, device):
        data = json.loads((ROOT / "views.json").read_text())

        def ar(x):
            return t.tensor(x, device=device, dtype=t.float32)

        self.T = ar([c["T"] for c in data])
        self.K = ar([c["K"] for c in data])
        self.f = self.K[:, [0, 1], [0, 1]]
        self.c = self.K[:, :2, 2]
        self.dist = ar([c["D"] for c in data])
        self.crop = ar([[92, 0], [64, 0], [266, 0]])
        self.width = ar([240, 320, 320])
        self.sigma = ar([[0.148, 0.332], [0.226, 0.276], [0.187, 0.269]])
        self.bias = ar([[0.009, -0.262], [-0.168, 0.044], [0.063, -0.105]])
        self.delay = ar([0.070, 0.0673, 0.0805])
        self.motion = ar([1.0, 0.0, 0.0])[None, :, None]

    def pose(self, p, n):
        # First-order rigid transform from changes in paddle pose. Side cameras are fixed.
        a, b = n[:, 0], n[:, 1]
        o = t.zeros_like(a)
        skew = t.stack([o, o, a, o, o, b, -a, -b, o], 1).view(-1, 3, 3)
        m = self.T[None, :, :3, :]
        d = t.bmm(skew, m[:, 0].expand(len(p), -1, -1))
        return m + self.motion[..., None] * (
            d[:, None] + t.nn.functional.pad(p[:, None, :, None], (3, 0))
        )

    def distort(self, q):
        x, y = q.unbind(-1)
        k, l, p, r, m = self.dist.unbind(-1)
        s = x * x + y * y
        scale = 1 + s * (k + s * (l + s * m))
        return t.stack(
            (
                x * scale + 2 * p * x * y + r * (s + 2 * x * x),
                y * scale + 2 * r * x * y + p * (s + 2 * y * y),
            ),
            -1,
        )

    def project(self, x, T):
        xyz = ((x[:, None, :] - T[..., 3])[..., None] * T[..., :3]).sum(-2)
        z = xyz[:, :, 2]
        uv = self.distort(xyz[:, :, :2] / z[:, :, None].clamp(min=0.04)) * self.f + self.c
        d = uv - self.crop
        margin = t.minimum(d.amin(-1), self.width - d.amax(-1))
        vis = (z > 0.06) & (margin > 1.5 + self.f[:, 0] * 0.020 / z.clamp(min=0.04))
        return uv, vis

    def bearings(self, uv, T):
        u = (uv - self.c) / self.f
        q = u
        for _ in range(3):
            q = q + u - self.distort(q)
        b = (T[..., :2] * q[:, :, None, :]).sum(-1) + T[..., 2]
        return b / dot(b, b).sqrt().clamp(min=1e-6)

    def pair(self, uv, vis, T, exposure, arrival):
        # Combine the earliest received valid stereo pair for each exposure.
        b = self.bearings(uv, T)
        a = T[..., 3]
        d = b.roll(1, 1)
        e = a.roll(1, 1)
        w = a - e
        co = dot(b, d)
        bw = dot(b, w)
        dw = dot(d, w)
        den = (1 - co.square()).clamp(min=0.0001)
        x = a + b * (co * dw - bw) / den
        y = e + d * (dw - co * bw) / den
        ok = vis & vis.roll(1, 1) & ((x - y).square().sum(-1) < 0.012**2)
        arrive = t.maximum(arrival, arrival.roll(1, 1)).masked_fill(~ok, float("inf"))
        time, idx = arrive.min(1, keepdim=True)
        xyz = ((x + y) * 0.5).gather(1, idx[..., None].expand(-1, 1, 3)).squeeze(1)
        exp = ((exposure + exposure.roll(1, 1)) * 0.5).gather(1, idx)
        return t.cat([xyz, exp, time], 1)


def estimate(hist, now, lag=0.070, *, min_eta=None):
    # One state per exposure, fit p(t) = p0 + v0 t - .5 g t^2 with time measured from now.
    dt = hist[:, :, 3:4] - now[:, None]
    good = (hist[:, :, 4:5] <= now[:, None]) & (dt <= 0) & (dt > -0.42)
    w = good.float()
    count = w.sum(1)
    den = count.clamp(min=1)
    center = (dt * w).sum(1) / den
    d = dt - center[:, None]
    f = (d.square() * w).sum(1).clamp(min=0.00001)
    x = t.cat([hist[:, :, :2], hist[:, :, 2:3] + 4.905 * dt.square()], 2)
    v = (w * d * x).sum(1) / f
    p = (w * x).sum(1) / den - v * center
    disc = v[:, 2:3].square() + 19.62 * (p[:, 2:3] - 0.020)
    eta = (v[:, 2:3] + t.sqrt(disc.clamp(min=0))) / 9.81
    xy = p[:, :2] + eta * v[:, :2]
    age = (-dt).masked_fill(~good, 5).amin(1)
    ok = (
        (count >= 3)
        & (f > 0.00039)
        & (eta > (lag if min_eta is None else min_eta))
        & (disc > 0)
        & (eta < 0.9)
        & (v[:, :2].norm(dim=1, keepdim=True) < 0.65)
    )
    pred = p + v * lag
    pred = t.cat([pred[:, :2], pred[:, 2:3] - 4.905 * lag**2], 1)
    vel = t.cat([v[:, :2], v[:, 2:3] - 9.81 * lag], 1)
    return ok, pred, vel, xy, eta, age, count
