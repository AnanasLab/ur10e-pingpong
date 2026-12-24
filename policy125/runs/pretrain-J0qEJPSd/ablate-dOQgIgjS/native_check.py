"""Paired native Sorbonne validation of the transferred 40-input policies. No hardware."""

import csv, json, os, sys
import numpy as np
import multiprocessing as mp
from simworker import Scene
from rig import Q


class Validate(Scene):
    def reset(self):
        self.previous = [float(x[0]) for x in self.task.touch]
        super().reset()


def action(m, x, s):
    if not m:
        return np.zeros(5)
    inputs = np.r_[x[:21], x[27:], 4 * (s.obs["q"] - Q), 2 * s.obs["dq"]].astype("f")
    for j in (0, 2, 4):
        out = m[str(j) + ".weight"] @ inputs + m[str(j) + ".bias"]
        inputs = np.tanh(out)
    return out[:5]


def worker(job):
    start, end = job
    s = Validate(0, "")
    models = {"base": {}}
    for name in ("projection", "xyz"):
        with np.load("kin-" + name + "-48.npz") as f:
            models[name] = dict(f)
    rows = []
    for seed in range(start, end):
        for label, m in models.items():
            s.start("proxy")
            s.seq = seed
            s.reset()
            x = s.features()
            done = False
            for j in range(384):
                a = action(m, x, s)
                x, r, done = s.step(a, None)
                if done:
                    break
            times = s.previous if done else [float(h[0]) for h in s.task.touch]
            count = sum(np.diff(times) >= 0.2)
            rows.append(
                dict(
                    seed=seed,
                    model=label,
                    complete_flights=int(count),
                    hits=len(times),
                    tracked=s.forecasts,
                    ticks=j + 1,
                    blocked=s.blocks,
                    censored=int(not done),
                )
            )
    s.task.close()
    return rows


if __name__ == "__main__":
    os.environ["PING_LOFT"] = "1"
    with open("crops.bin", "wb") as f:
        f.truncate(32 * 3 * 320 * 320 * 3)
    n = int(sys.argv[1])
    with mp.get_context("forkserver").Pool(min(12, n)) as p:
        jobs = [(114001 + i, 114001 + min(i + 4, n)) for i in range(0, n, 4)]
        result = [r for batch in p.map(worker, jobs) for r in batch]
    with open("native.csv", "w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=result[0])
        c.writeheader()
        c.writerows(result)
    for label in ("base", "projection", "xyz"):
        rows = [x for x in result if x["model"] == label]
        flights = np.array([x["complete_flights"] for x in rows])
        print(
            label,
            len(rows),
            flights.mean(),
            (flights >= 5).sum(),
            (flights >= 10).sum(),
            sum(x["blocked"] for x in rows),
            sum(x["censored"] for x in rows),
        )
