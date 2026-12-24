"""Bounded GPU pretrain. No renderer, no privileged input to either network."""

import argparse, time, json, math
import torch as t, numpy as np
from torch import nn
from fast import Fast
import os

KIN = os.getenv("PING_KIN", "0") == "1"
PREFIX = "kin-" if KIN else ""


def net():
    m = nn.Sequential(
        nn.Linear(40 if KIN else 28, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 6),
    )
    with t.no_grad():
        m[-1].weight[:5] *= 0.08
        m[-1].bias.zero_()
    return m.cuda()


class Batch:
    def __init__(self, n, kind="projection", lo=0.30, hi=0.5, seed=731, drag=True):
        t.manual_seed(seed)
        self.a = t.zeros(n, 5, device="cuda")
        warm = Fast(n, kind=kind, lo=lo, hi=hi, drag=drag, kin=KIN)
        for _ in range(3):
            warm.step(self.a)
        del warm
        t.cuda.synchronize()
        t.manual_seed(seed)
        self.env = Fast(n, kind=kind, lo=lo, hi=hi, drag=drag, kin=KIN)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=t.cuda.current_stream()):
            self.out = self.env.step(self.a)

    def step(self, act):
        self.a.copy_(act)
        self.graph.replay()
        return self.out


def lp(a, m):
    return -0.5 * ((a - m) / 0.48).square().sum(-1)


def step(b, model, opt, k=64):
    ex = []
    with t.no_grad():
        for _ in range(k):
            x = b.env.obs.clone()
            y = model(x)
            a = y[:, :5] + 0.48 * t.randn_like(y[:, :5])
            _, r, d, h, L, g = b.step(a)
            ex.append(
                (
                    x,
                    a,
                    lp(a, y[:, :5]),
                    y[:, 5],
                    r[:, 0].clone(),
                    d[:, 0].clone(),
                    h[:, 0].clone(),
                    g[:, 0].clone(),
                )
            )
        x, a, log, vs, r, done, hits, good = map(t.stack, zip(*ex))
        nv = t.cat([vs[1:], model(b.env.obs)[None, :, 5]], 0)
        gamma = 0.995 * (1.0 - done)
        td = r + gamma * nv - vs
        adv = t.empty_like(td)
        acc = 0.0
        for j in reversed(range(k)):
            acc = td[j] + 0.97 * gamma[j] * acc
            adv[j] = acc
        target = (adv + vs).flatten()
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten()
        x = x.flatten(0, 1)
        a = a.flatten(0, 1)
        log = log.flatten()
    tic = t.cuda.Event(enable_timing=True)
    tic.record()
    old = model[-1].weight[:5].detach().clone()
    for _ in range(4):
        for ix in t.randperm(len(x), device="cuda").split(8192):
            y = model(x[ix])
            ratio = t.exp(lp(a[ix], y[:, :5]) - log[ix])
            loss = (
                -t.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                + 0.25 * (target[ix] - y[:, 5]).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            opt.step()
    end = t.cuda.Event(enable_timing=True)
    end.record()
    stats = t.stack(
        [
            r.mean(),
            hits.mean(),
            done.mean(),
            good.mean(),
            (model[-1].weight[:5].detach() - old).abs().max(),
            loss.detach(),
        ]
    ).tolist()
    assert np.isfinite(stats).all() and stats[4] > 0
    return dict(
        reward=stats[0],
        hit_rate=stats[1],
        reset=stats[2],
        valid=stats[3],
        change=stats[4],
        loss=stats[5],
        optim_s=tic.elapsed_time(end) * 0.001,
    )


def measure(n, count, kind, tag, save=False):
    t.manual_seed(930)
    model = net()
    opt = t.optim.Adam(model.parameters(), lr=0.0004, eps=1e-5, fused=True)
    b = Batch(n, kind=kind, seed=9381)
    rows = []
    t.cuda.reset_peak_memory_stats()
    for j in range(count):
        t.cuda.synchronize()
        t0 = time.perf_counter()
        d = step(b, model, opt)
        t.cuda.synchronize()
        dt = time.perf_counter() - t0
        d.update(
            n=n,
            i=j,
            kind=kind,
            seconds=dt,
            transitions=n * 64,
            rate=n * 64 / dt,
            sim_rate=n * 64 * 0.016 / dt,
            MiB=t.cuda.max_memory_allocated() / 2**20,
        )
        rows.append(d)
        if j < 4 or j % 8 == 7 or j == count - 1:
            print(
                tag,
                j,
                n,
                round(d["rate"]),
                round(d["sim_rate"]),
                round(d["MiB"]),
                [
                    round(d[z], 5)
                    for z in ["reward", "hit_rate", "reset", "valid", "change", "loss"]
                ],
                flush=True,
            )
        if save and (j == count - 1 or j % 16 == 15):
            np.savez(
                f"{tag}-{j + 1}.npz",
                **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()},
            )
    json.dump(rows, open(tag + ".json", "w"), indent=2)
    return model


@t.no_grad()
def check(model, n, kind, zero=False, lo=0.30, hi=0.5):
    b = Batch(n, kind=kind, lo=lo, hi=hi, seed=184361, drag=True)
    active = t.ones(n, 1, device="cuda")
    length = t.zeros_like(active)
    rewards = t.zeros_like(active)
    valid = t.zeros_like(active)
    steps = t.zeros_like(active)
    x = b.env.obs
    for i in range(384):
        act = model(x)[:, :5]
        x, r, d, h, L, g = b.step(act * 0 if zero else act)
        length.add_(active * h)
        rewards.add_(active * r)
        steps.add_(active)
        valid.add_(active * g)
        active.mul_(1 - d)
    return dict(
        n=n,
        kind=kind,
        zero=zero,
        lo=lo,
        hi=hi,
        mean=length.mean().item(),
        median=length.median().item(),
        ret=rewards.mean().item(),
        ge2=int((length >= 2).sum()),
        ge5=int((length >= 5).sum()),
        ge10=int((length >= 10).sum()),
        censored=int(active.sum()),
        valid=(valid.sum() / steps.sum()).item(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["measure", "learn", "evaluate"])
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--kind", default="projection")
    p.add_argument("--n", type=int, default=4096)
    args = p.parse_args()
    t.backends.cuda.matmul.allow_tf32 = not KIN
    print(t.cuda.get_device_name(), t.cuda.mem_get_info(), flush=True)
    with t.cuda.stream(t.cuda.Stream()):
        if args.mode == "measure":
            for n in [256, 1024, 2048, 4096]:
                measure(n, 5, "projection", PREFIX + "speed" + str(n))
        elif args.mode == "learn":
            measure(args.n, args.count, args.kind, PREFIX + args.kind, True)
        else:
            results = []
            for tag in ["base", "projection", "xyz"]:
                model = net()
                if tag != "base":
                    ck = np.load(PREFIX + tag + "-" + str(args.count) + ".npz")
                    model.load_state_dict({k: t.tensor(v) for k, v in ck.items()})
                for kind in ["projection", "xyz"]:
                    row = check(model, args.n, kind, zero=tag == "base")
                    row["train"] = tag
                    print(row, flush=True)
                    results.append(row)
            json.dump(results, open(PREFIX + "evaluation.json", "w"), indent=2)
