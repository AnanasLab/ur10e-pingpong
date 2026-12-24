"""Rebuild measured rates from recorded events, with the first speed batch omitted."""

import csv, json
from pathlib import Path
import numpy as np


def load(name):
    return json.loads(Path(name + ".json").read_text())


def speed(rows):
    return sum(r["transitions"] for r in rows) / sum(r["seconds"] for r in rows)


cap = load("capture")
assert cap["triples"] == 4096 and len(cap["intervals"]) == 32
print("RGB 3-view throughput", cap["triples"] / cap["total_sec"], cap["total_sec"])
with open("throughput.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["model", "N", "rounds", "transitions", "seconds", "steps_s", "sim_s_s"])
    for pre in ("", "kin-"):
        for task in ("speed256", "speed1024", "speed2048", "speed4096", "projection", "xyz"):
            rows = load(pre + task)
            if task.startswith("speed"):
                rows = rows[1:]
            assert all(r["change"] > 0 and r["transitions"] == r["n"] * 64 for r in rows)
            v = speed(rows)
            line = [
                pre + task,
                rows[0]["n"],
                len(rows),
                sum(r["transitions"] for r in rows),
                round(sum(r["seconds"] for r in rows), 5),
                round(v, 1),
                round(0.016 * v, 2),
            ]
            out.writerow(line)
            print(*line)
data = list(csv.DictReader(open("native.csv")))


def values(m):
    q = [x for x in data if x["model"] == m]
    assert [int(x["seed"]) for x in q] == list(range(114001, 114129))
    return np.array([int(x["complete_flights"]) for x in q])


for key in ("base", "projection", "xyz"):
    y = values(key)
    d = y - values("base")
    print(
        "native",
        key,
        len(y),
        y.mean(),
        sum(y >= 5),
        "paired +/=/-",
        sum(d > 0),
        sum(d == 0),
        sum(d < 0),
    )
if Path("precision.json").exists():
    doc = load("precision")
    print("static", doc["static"])
    print("paired", doc["paired"])
    for flag in [False, True]:
        timed = [r for r in doc["speed"] if r["tf32"] == flag]
        print("TF32 enabled", flag, "rate", round(speed(timed)), [round(r["rate"]) for r in timed])
