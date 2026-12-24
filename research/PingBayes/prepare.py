"""Extract measurement and scoring streams once from the two existing experiments."""

import csv
import json
from pathlib import Path

import numpy as np
from rig import NAMES, P, configure, ctrl
from sorbonne.model import cameras

from experiment import cv, lens

src = Path("../PingNano")


def tf(row, j):
    return cameras(ctrl.poses(ctrl.target(row[13:19], 0.0285)))[NAMES[j]]


def run():
    configure()
    m = {
        r["key"]: r
        for f in src.glob("meta?.jsonl")
        for r in map(json.loads, f.read_text().splitlines())
        if r["i"] >= 36
    }
    with open(src / "detections.csv") as f:
        det = {r["key"]: r for r in csv.DictReader(f) if r["model"] == "fine320"}
    with open(src / "arcs.csv") as f:
        ref = {
            r["i"]: [float(r["xy_mm"]), float(r["time_ms"])]
            for r in csv.DictReader(f)
            if r["model"] == "fine320" and float(r["threshold"]) == 0.25
        }
    gpu = np.median(json.loads((src / "gpu_ms.json").read_text())["fine320"])
    val = []
    test = {}
    truth = {}
    for i in range(36, 48):
        with np.load(f"../PingThree/three/{i}.npz") as f:
            a = f["a"]
        arrivals = []
        for j in range(3):
            g = np.random.default_rng([18, i, j])
            arrivals.append(
                0.001
                * (gpu + [70.0, 67.3, 80.5][j] + g.uniform(-15, 15) + g.uniform(-25, 25, 80))
            )
        for key, r in m.items():
            if r["i"] != i:
                continue
            j = r["j"]
            stamp = r["t"]
            pr = det[key]
            if float(pr["score"]) < 0.25:
                continue
            b = np.array([float(pr[q]) for q in ["x1", "y1", "x2", "y2"]])
            uv = (b[2:] + b[:2]) * 0.5 + [r["x"] - 0.5, r["y"] - 0.5]
            edge = min(*b[:2], *(r["s"] - b[2:]))
            idx = int(stamp / 0.008)
            f = stamp / 0.008 - idx
            row = a[idx] * (1 - f) + a[idx + 1] * f
            T = tf(row, j) if i < 40 else np.array(r["T"])
            if i >= 40:
                np.testing.assert_allclose(T, tf(row, j), atol=1e-9)
            T[:3, 3] -= P
            if i < 40:
                if r["synthetic"] or r["empty"] or r["status"] != "full" or edge < 1.5:
                    continue
                x = (row[1:4] - T[:3, 3]) @ T[:3, :3]
                K, D = lens(j, (640, 480) if j else (424, 240))
                ideal = cv.projectPoints(x[None, :], np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
                val.append([i, j, stamp, r["exp"], *uv, *(uv - ideal)])
            else:
                k = int(key.split("_")[1])
                test.setdefault(i, []).append(
                    dict(
                        j=j,
                        t=stamp,
                        arrive=stamp + arrivals[j][k],
                        T=T.tolist(),
                        uv=uv.tolist(),
                        edge=edge,
                        score=float(pr["score"]),
                        exposure=r["exp"],
                    )
                )
                if i not in truth:
                    keep = (a[:, 0] > r["t0"] - 0.016) & (a[:, 0] < r["end"] + 0.016)
                    truth[i] = dict(
                        begin=r["t0"],
                        end=r["end"],
                        contact=r["contact"],
                        states=a[keep, :7].tolist(),
                        baseline=ref[str(i)],
                    )
    with open("calibration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("i j t duration u v du dv".split())
        w.writerows(val)
    Path("measurements.json").write_text(json.dumps(test))
    Path("reference.json").write_text(json.dumps(truth))
    for j in range(3):
        v = np.array([a for a in val if a[1] == j])
        print(
            j,
            len(v),
            "errors p50",
            np.median(v[:, -2:], 0),
            "std",
            v[:, -2:].std(0),
            "mean",
            v[:, -2:].mean(0),
        )
        for s in (0.004, 0.014):
            r = v[v[:, 3] == s]
            print(s, len(r), np.median(r[:, -2:], 0), r[:, -2:].std(0))


if __name__ == "__main__":
    run()
