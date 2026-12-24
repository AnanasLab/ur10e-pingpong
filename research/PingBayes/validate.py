"""Replay the PingDetector interface in actual delivery order. No GPU or robot."""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from estimator import Noise, calibration, estimate, session_offsets
from tracker import CAMERAS, ZERO, Tracker


def push(tracker, q):
    box = dict(
        camera=CAMERAS[q["j"]],
        exposure_s=q["t"],
        u=q["uv"][0],
        v=q["uv"][1],
        confidence=q["score"],
        touches_edge=q["edge"] < 1.5,
    )
    T = np.array(q["T"])
    T[:3, 3] += ZERO
    return tracker.add(box, q["arrive"], T)


def run():
    tracks = json.loads(Path("measurements.json").read_text())
    ref = json.loads(Path("reference.json").read_text())
    cal = calibration()
    tests, good, timings = 0, 0, []
    for blocks in (False, True):
        noise = Noise(camera_px=session_offsets()) if blocks else Noise()
        for label, obs in tracks.items():
            r = ref[label]
            tracker = Tracker(blocks=blocks)
            tracker.reset(r["begin"])
            by_arrival = sorted(obs, key=lambda q: q["arrive"])
            n = 0
            assert tracker.forecast(r["begin"]) is None
            for lead in (0.25, 0.20, 0.15, 0.10):
                now = np.floor((r["end"] - lead) / 0.008) * 0.008
                while n < len(by_arrival) and by_arrival[n]["arrive"] <= now:
                    push(tracker, by_arrival[n])
                    assert not push(tracker, by_arrival[n])
                    n += 1
                online = tracker.forecast(now)
                offline = estimate(obs, now, cal, noise)
                assert online is not None
                for k in offline:
                    np.testing.assert_allclose(online[k], offline[k], rtol=1e-8, atol=1e-10)
                assert np.linalg.eigvalsh(online["covariance"]).min() > 0
                tests += 1
                if lead == 0.15:
                    for _ in range(12):
                        start = perf_counter_ns()
                        tracker.forecast(now)
                        timings.append((blocks, (perf_counter_ns() - start) * 1e-6))
                    # Giving the estimator yet-to-arrive observations cannot affect the result.
                    for q in by_arrival[n:]:
                        push(tracker, dict(q, uv=[-999.0, 999.0]))
                    np.testing.assert_allclose(
                        tracker.forecast(now)["position"], offline["position"]
                    )
                    tracker = Tracker(blocks=blocks)
                    tracker.reset(r["begin"])
                    for q in by_arrival[:n]:
                        push(tracker, q)
                    good += 1
            tracker.reset(r["end"])
            assert not any(push(tracker, q) for q in obs)
            assert tracker.forecast(r["end"]) is None
    print("matched forecasts", tests, "future exclusion tests", good)
    assert tests == 64 and good == 16
    for flag in (False, True):
        d = [x for f, x in timings if f == flag]
        print("blocks", flag, "calls", len(d), "median and p95, ms", np.percentile(d, [50, 95]))


if __name__ == "__main__":
    run()
