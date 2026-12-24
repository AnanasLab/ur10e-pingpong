"""A common GPU policy, batched YOLO and synchronous clipped PPO updates. For timing only."""

import os
import sys
import time

wire = os.fdopen(os.dup(1), "wb", buffering=0)
os.dup2(2, 1)
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

torch.set_num_threads(1)
device = "cuda"
clock = time.perf_counter


def reply(b):
    buf = memoryview(b).cast("B")
    while len(buf):
        n = wire.write(buf)
        buf = buf[n:]


def line(s):
    reply((s + "\n").encode())


def read(n, d):
    return np.frombuffer(sys.stdin.buffer.read(n * d * 4), "<f4").reshape(n, d).copy()


def totensor(a):
    return torch.as_tensor(a, device=device, dtype=torch.float32)


def logp(a, m):
    return -0.5 * ((a - m) / 0.32).square().sum(-1)


class PPO:
    def __init__(self, n, k):
        torch.manual_seed(401)
        self.n = n
        self.K = k
        self.net = nn.Sequential(
            nn.Linear(34, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 6)
        ).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=0.0003, eps=1.0e-5)
        self.rows = []

    @torch.no_grad()
    def act(self, x):
        y = self.net(x)
        mean = y[:, :5]
        a = mean + torch.randn_like(mean) * 0.32
        self.prev = x, a, logp(a, mean), y[:, 5]
        reply(a.contiguous().cpu().numpy().tobytes())

    def step(self, d):
        d = totensor(d)
        x = d[:, :34]
        self.rows.append((*self.prev, d[:, 34], d[:, 35]))
        if len(self.rows) == self.K:
            torch.cuda.synchronize()
            t = clock()
            self.update(x)
            torch.cuda.synchronize()
            self.elapsed = clock() - t
        self.act(x)

    def update(self, last):
        x, a, lp, val, r, done = map(torch.stack, zip(*self.rows))
        self.rows = []
        with torch.no_grad():
            vnext = torch.cat((val[1:], self.net(last)[:, 5].unsqueeze(0)), 0)
            gamma = 0.995 * (1 - done)
            res = r + gamma * vnext - val
            gae = torch.empty_like(val)
            tmp = 0.0
            for i in reversed(range(self.K)):
                tmp = res[i] + 0.95 * gamma[i] * tmp
                gae[i] = tmp
            target = (val + gae).flatten()
            adv = ((gae - gae.mean()) / (gae.std() + 1e-6)).flatten()
            before = self.net[0].weight.detach().clone()
        x = x.flatten(0, 1)
        a = a.flatten(0, 1)
        lp = lp.flatten()
        for _ in range(4):
            for idx in torch.randperm(len(x), device=device).split(512):
                q = self.net(x[idx])
                m = q[:, :5]
                v = q[:, 5]
                ratio = torch.exp(logp(a[idx], m) - lp[idx])
                pg = -torch.minimum(
                    ratio * adv[idx], torch.clamp(ratio, 0.8, 1.2) * adv[idx]
                ).mean()
                loss = pg + 0.5 * (v - target[idx]).square().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
        self.change = float((self.net[0].weight.detach() - before).abs().max())
        assert np.isfinite(self.change) and self.change > 0


def detect(y, ims, n):
    batch = [ims[i, j, :w, :w] for i in range(n) for j, w in enumerate((240, 320, 320))]
    results = y.predict(
        batch, device=0, verbose=False, rect=False, half=True, imgsz=320, conf=0.25, max_det=1
    )
    arr = np.zeros((n, 3, 3), "f")
    for k, res in enumerate(results):
        if not len(res.boxes):
            continue
        i, j = divmod(k, 3)
        x, w = ((92, 240), (64, 320), (266, 320))[j]
        a, b, c, d, score, cls = res.boxes.data[0].cpu().numpy()
        if min(a, b, w - c, w - d) < 1.5:
            continue
        arr[i, j] = x + 0.5 * (a + c) - 0.5, 0.5 * (b + d) - 0.5, score
    return arr


line("loaded")
y = None
ims = np.memmap("/work/crops.bin", dtype=np.uint8, mode="r", shape=(32, 3, 320, 320, 3))
while True:
    head = sys.stdin.buffer.readline().decode().strip().split()
    if not head:
        break
    what = head[0]
    if what == "init":
        n, k, images = map(int, head[1:])
        p = PPO(n, k)
        if images and y is None:
            y = YOLO("best.pt")
            assert y.names == {0: "ping_pong_ball"}
        line("ready")
    elif what == "begin":
        p.act(totensor(read(n, 34)))
    elif what == "detect":
        reply(detect(y, ims, n).tobytes())
    elif what == "step":
        p.step(read(n, 36))
    elif what == "metrics":
        line(f"{p.elapsed} {p.change}")
    else:
        raise RuntimeError(what)
