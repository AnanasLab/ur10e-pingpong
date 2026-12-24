"""Aggregate wall-clock rates. The first rollout per scene count and mode is warm-up."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def aggregate(root):
    groups = defaultdict(list)
    for path in sorted(Path(root).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            d = json.loads(line)
            if d["rep"] < 0:
                continue
            key = ("physics" if path.stem == "physics32" else path.stem, d["mode"], d["n"])
            groups[key].append(d)
    rows = []
    for (run, mode, n), g in sorted(groups.items()):
        reps = len(g)
        required = 5 if run in ("loft", "low") else 3
        if reps != required and "--partial" in sys.argv:
            continue
        assert sorted(t["rep"] for t in g) == list(range(required)), (run, n, reps)

        def total(k):
            return sum(t[k] for t in g)

        for t in g:
            assert abs(t["sim"] - n * t["K"] * 0.016) < 1.0e-7
            assert abs(t["x"] - t["sim"] / t["seconds"]) < 1.0e-7
            if mode in ("proxy", "rgb"):
                assert t["boxes"] > 0 and t["delta"] > 0 and t["update_s"] > 0
            if mode != "physics":
                assert abs(t["shots"] / n - t["K"] * 0.96) < 1
        x = total("sim") / total("seconds")
        r = dict(
            run=run,
            mode=mode,
            scenes=n,
            intervals=reps,
            decisions=n * total("K"),
            total_sim_s=total("sim"),
            wall_s=total("seconds"),
            sim_s_per_s=x,
            per_scene=x / n,
            decisions_s=x * 62.5,
            min_x=min(t["x"] for t in g),
            max_x=max(t["x"] for t in g),
            rgb_frames_s=3 * total("shots") / total("seconds")
            if mode in ("render", "rgb")
            else 0,
            yolo_pct=100 * total("detect_s") / total("seconds"),
            learner_pct=100 * total("policy_s") / total("seconds"),
            optim_pct=100 * total("update_s") / total("seconds"),
            valid_forecast_pct=100 * total("forecasts") / (n * total("K")),
            min_free_MiB=min(t["gpu"][0] for t in g),
            samples_8h=x * 62.5 * 3600 * 8 if mode in ("proxy", "rgb") else 0,
        )
        rows.append({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    return rows


if __name__ == "__main__":
    rows = aggregate("data")
    with open("summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            "{run:7} {mode:7} {scenes:2} {sim_s_per_s:6.2f}x [{min_x:.2f},{max_x:.2f}] each {per_scene:5.2f} valid {valid_forecast_pct:4.1f}% detect {yolo_pct:.1f}%".format(
                **r
            )
        )
