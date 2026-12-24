"""Paired RGB and noise-only observation replay on held-out native drops."""

import torch as t, numpy as np, json
from camera import Cameras, estimate


def evaluate():
    t.set_num_threads(1)
    t.manual_seed(731024)
    data = np.load("capture.npz")
    load = lambda k: t.from_numpy(data[k]).float()
    n = 256
    h = 16
    B = n * h
    c = Cameras("cpu")
    pos = load("xyz")
    vel = load("v")
    T = load("T")[..., :3, :].clone()
    T[..., 3] -= t.tensor([0.1, -1.03, 0.16])
    now = load("t").view(-1, 1)
    assert t.allclose(now[:16].flatten(), t.arange(2, 18) * 0.016)
    uv, vis = c.project(pos, T)
    b = load("yolo")
    real = b[:, :, 2] >= 0.25
    print("boxes real and simulated FOV", real.sum(0), vis.sum(0))
    offset = (b[:, :, :2] - uv)[real & vis]
    print("pixel residual median", offset.norm(dim=1).median().item())
    assert offset.norm(dim=1).median().item() < 1.5

    def episode(cols):
        return t.rand(n, cols).repeat_interleave(h, 0)

    def gauss():
        return t.randn(n, 3, 2).repeat_interleave(h, 0)

    delivery = now + c.delay + 0.00946558 + 0.03 * (episode(3) - 0.5) + 0.05 * (t.rand(B, 3) - 0.5)
    stamp = now + t.randn(n, 3).repeat_interleave(h, 0) * 0.0015 + t.randn(B, 3) * 0.0005
    shift = gauss() * 0.45 + t.randn(B, 3, 2) * 0.25
    keep = t.rand(B, 3) > 0.025
    # Raw XYZ with the same latency budget, no visibility mask.
    raw = t.cat(
        [pos + t.randn_like(pos) * 0.002, stamp.mean(1, True), delivery.median(1, True).values], 1
    )
    streams = {
        "RGB": c.pair(b[:, :, :2] - c.bias + shift, real & keep, T, stamp, delivery),
        "projection": c.pair(
            uv + c.sigma * t.randn(B, 3, 2) + shift, vis & keep, T, stamp, delivery
        ),
        "xyz2mm": raw,
    }
    truth = pos.view(n, h, 3)
    v = vel.view(n, h, 3)
    rows = []
    for k in [8, 10, 11]:
        when = now.view(n, h, 1)[:, k]
        assert load("hit").view(n, h)[:, k].max() == 0
        p = truth[:, k]
        u = v[:, k]
        reach = p + u * 0.07
        reach[:, 2] -= 4.905 * 0.07**2
        eta = (u[:, 2] + (u[:, 2] ** 2 + 19.62 * (p[:, 2] - 0.02)).sqrt()) / 9.81
        target = p[:, :2] + u[:, :2] * eta[:, None]
        # Score at times with at least 70 ms remaining until the nominal return.
        possible = eta > 0.070
        masks = []
        for name, m in streams.items():
            ok, x, _, xy, pred, age, count = estimate(m.view(n, h, 5), when)
            good = ok[:, 0] & possible
            masks.append(good)
            err = (x - reach).norm(dim=1) * 1000
            errxy = (xy - target).norm(dim=1) * 1000
            row = dict(
                ms=round(when[0].item() * 1000),
                mode=name,
                n=int(possible.sum()),
                valid=int(good.sum()),
                xyz_mm=float(err[good].quantile(0.5)),
                p95=float(err[good].quantile(0.95)),
                xy_mm=float(errxy[good].quantile(0.5)),
                within5=int((good & (err < 5)).sum()),
            )
            print(row)
            rows.append(row)
        print(
            "joint validity",
            int((masks[0] & masks[1]).sum()),
            "different",
            int((masks[0] ^ masks[1]).sum()),
        )
        rows[-2]["disagree"] = int((masks[0] ^ masks[1]).sum())
    z0 = t.tensor(
        [np.random.default_rng([874, int(seed)]).uniform(0.30, 0.50) for seed in data["seed"][::h]]
    )
    assert (z0 - truth[:, 0, 2] + v[:, 0, 2] * 0.032 + 4.905 * 0.032**2).abs().max() < 0.0006
    trial = {}
    for name, m in streams.items():
        possible = t.zeros(n, dtype=t.bool)
        for step in range(5, 17):
            when = t.full((n, 1), step * 0.016)
            p = truth[:, 0]
            u = v[:, 0]
            impact = 0.032 + (u[:, 2] + (u[:, 2] ** 2 + 19.62 * (p[:, 2] - 0.02)).sqrt()) / 9.81
            ok, *_ = estimate(m.view(n, h, 5), when)
            possible |= ok[:, 0] & (impact >= when[:, 0] + 0.070)
        trial[name] = possible
    groups = []
    for lo, hi in [(0.30, 0.35), (0.35, 0.40), (0.40, 0.45), (0.45, 0.50), (0.3, 0.5)]:
        mask = (z0 >= lo) & (z0 < hi)
        row = dict(
            lo=lo,
            hi=hi,
            n=int(mask.sum()),
            mismatch=int(((trial["projection"] ^ trial["RGB"]) & mask).sum()),
        )
        for name in trial:
            row[name] = int((trial[name] & mask).sum())
        print(row)
        groups.append(row)
    json.dump(groups, open("availability.json", "w"), indent=2)
    json.dump(rows, open("pair.json", "w"), indent=2)


if __name__ == "__main__":
    evaluate()
