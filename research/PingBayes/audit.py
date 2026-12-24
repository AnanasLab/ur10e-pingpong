import csv
import json
from pathlib import Path

import numpy as np

from estimator import (
    Noise,
    available,
    calibration,
    estimate,
    ray_array,
    session_offsets,
)
from forecast_flight import packet


def save(name, items):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)


def prior(obs, now, cal, trim=False, bias=False):
    seen = available(obs, now, trim)
    if len(seen) < 5:
        return
    rays = ray_array(seen, cal[0] if bias else np.zeros((3, 2)))
    d = packet(rays, now, k=0.0)
    if d is None:
        return
    h = 0.070
    d["now_position"] = (
        d["position"] - d["velocity"] * h + np.array([0.0, 0.0, -0.5 * 9.81 * h * h])
    )
    return d


def corrupt(obs, noise, i, seed):
    if seed < 0:
        return obs
    rng = np.random.default_rng([8182, int(i), seed])
    offsets = rng.normal(0, noise.camera_px, (3, 2))
    clocks = rng.normal(0, noise.clock_s, 3)
    return [
        dict(
            q,
            uv=np.array(q["uv"]) + offsets[q["j"]] + rng.normal(0, noise.detection_px, 2),
            t=q["t"] + clocks[q["j"]] + rng.normal(0, noise.jitter_s),
        )
        for q in obs
    ]


def run(n=32):
    z = json.loads(Path("reference.json").read_text())
    measurements = json.loads(Path("measurements.json").read_text())
    cal = calibration()
    results = []
    block_sd = session_offsets()
    for seed in range(-1, n):
        mode = "recorded" if seed < 0 else "stress"
        noise = Noise() if seed < 0 else Noise(0.45, 0.0015, 0.0005, 0.25)
        for i, q in measurements.items():
            obs = corrupt(q, noise, i, seed)
            r = z[i]
            a = np.array(r["states"])

            def truth(t):
                return np.array([np.interp(t, a[:, 0], a[:, c]) for c in range(1, 4)])

            for lead in [250, 200, 150, 100] if seed < 0 else [150]:
                now = np.floor((r["end"] - lead * 0.001) / 0.008) * 0.008
                models = {
                    "original": prior(obs, now, cal),
                    "bayes": estimate(obs, now, cal, noise),
                    "calibrated": prior(obs, now, cal, trim=True, bias=True),
                }
                block_noise = Noise(
                    np.hypot(block_sd, noise.camera_px),
                    noise.clock_s,
                    noise.jitter_s,
                    noise.detection_px,
                )
                models["blocks"] = estimate(obs, now, cal, block_noise)
                if seed < 0:
                    models.update(
                        trim=prior(obs, now, cal, trim=True),
                        weights=estimate(obs, now, cal, noise, correct=False),
                    )
                else:
                    # Same marginal noise, different correlations. No access to the random draws.
                    marginal = Noise(
                        jitter_s=np.hypot(noise.jitter_s, noise.clock_s),
                        detection_px=np.hypot(noise.detection_px, noise.camera_px),
                    )
                    models.update(
                        independent=estimate(obs, now, cal, marginal),
                        fixed=estimate(obs, now, cal, Noise()),
                    )

                for name, o in models.items():
                    row = dict(
                        model=name,
                        case=mode,
                        seed=seed,
                        flight=i,
                        lead=lead,
                        ok=int(o is not None),
                        now_mm="",
                        future_mm="",
                        xy_mm="",
                        time_ms="",
                        ex_mm="",
                        ey_mm="",
                        ez_mm="",
                        distance2="",
                    )
                    if o:
                        err = (o["position"] - truth(now + 0.070)) * 1000
                        row.update(
                            now_mm=np.linalg.norm(truth(now) - o["now_position"]) * 1e3,
                            future_mm=np.linalg.norm(err),
                            xy_mm=np.linalg.norm(o["return_xy"] - r["contact"]) * 1e3,
                            time_ms=abs(o["return_time"] - r["end"]) * 1e3,
                            ex_mm=err[0],
                            ey_mm=err[1],
                            ez_mm=err[2],
                        )
                        if "covariance" in o:
                            row["distance2"] = np.dot(
                                err, np.linalg.solve(o["covariance"][:3, :3] * 1.0e6, err)
                            )
                    if name == "original" and lead == 150 and seed < 0:
                        np.testing.assert_allclose(
                            [row["xy_mm"], row["time_ms"]], r["baseline"], atol=1.0e-7
                        )
                    results.append(row)
    save("results.csv", results)
    stats = []
    for case, lead, name in sorted(set((x["case"], x["lead"], x["model"]) for x in results)):
        group = [x for x in results if (x["case"], x["lead"], x["model"]) == (case, lead, name)]
        valid = [x for x in group if x["ok"]]
        row = dict(case=case, lead=lead, model=name, n=len(group), valid=len(valid))
        for k in ("now_mm", "future_mm", "xy_mm", "time_ms"):
            for pct in (50, 95):
                row[k + str(pct)] = (
                    round(float(np.percentile([x[k] for x in valid], pct)), 4) if valid else ""
                )
        row["hit_15"] = sum(x["xy_mm"] < 15 and x["time_ms"] < 15 for x in valid)
        d2 = [x["distance2"] for x in valid if x["distance2"] != ""]
        row["inside95"] = sum(x <= 7.814728 for x in d2) if d2 else ""
        stats.append(row)
        if lead == 150 or name in ["original", "bayes"]:
            print(*row.values())
    save("summary.csv", stats)


if __name__ == "__main__":
    run()
