"""URSim-only link expiry, disconnection, wall and direction reversal."""

from contextlib import ExitStack
import time, json, sys, socket
from pathlib import Path
import numpy as np
from .motion import Planner, feedback, RESERVE
from .executor import Link, session

io, dest = map(Path, sys.argv[1:])


def connect(port):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(2)
    s.connect(str(io / str(port)))
    return s


p = Planner()
results = []
for kind in ("silence", "disconnect"):
    time.sleep(0.35)
    with ExitStack() as stack:
        link = Link(stack, connect)
        r = link.begin(3)
        start = due = r["t"]
        p.reset(feedback(r["q"], 3))
        while r["t"] - start < 0.78:
            if r["t"] >= due - 1e-6 and link.seq == r["ack"]:
                speed = p.drive(
                    feedback(r["q"], 3),
                    r["v"],
                    ["shift", "1"] if kind == "disconnect" else ["1"],
                )
                link.seq += 1
                link.publish(speed)
                due = r["t"] + 0.008
            r = link.sample()
        cut = r["t"]
        pt = r["tcp"][:3]
        assert r["speed"] > 0.065
        if kind == "disconnect":
            link.socket.shutdown(socket.SHUT_RDWR)
            for _ in range(10):
                time.sleep(0.035)
                try:
                    link = Link(stack, connect)
                    break
                except RuntimeError:
                    pass
        peak = r["speed"]
        while True:
            r = link.sample()
            peak = max(peak, r["speed"])
            if not r["running"] or r["t"] - cut > 0.8:
                break
        rec = dict(
            case=kind,
            speed=peak,
            until_idle_ms=(r["t"] - cut) * 1000,
            after_mm=np.linalg.norm(pt - r["tcp"][:3]) * 1000,
            status=r["state"],
            end_speed=r["speed"],
        )
        print(rec, flush=True)
        assert (
            not r["running"]
            and r["state"] == 3
            and peak < 0.10
            and max(abs(r["v"])) < 0.0001
        )
        results.append(rec)
time.sleep(0.4)

log = []
blocked = None


def keys(r, t):
    global blocked
    if t > 13:
        return None
    if t < 0.25:
        return []
    if p.why and blocked is None:
        blocked = t
    if blocked is None or t < blocked + 0.4:
        return ["f"]
    if t < blocked + 0.8:
        return []
    if t < blocked + 1.5:
        return ["r"]
    if t < blocked + 2:
        return []
    return None


def report(r, x, v, why):
    log.append((r["t"], r["q"].tolist(), r["speed"], why))


try:
    speeds = []
    end = session(
        connect, 3, keys, report, planner=p, observe=lambda r: speeds.append(r["speed"])
    )
finally:
    (dest / "approach.json").write_text(json.dumps(log))
mm = [p.measure(feedback(row[1], 3))["stand"]["mm"] for row in log]
result = dict(
    case="floor",
    total=len(log),
    min_mm=min(mm),
    peak=max(speeds),
    blocked=sum(bool(r[3]) for r in log),
    end_mm=mm[-1],
)
print(result)
assert (
    blocked
    and result["peak"] < 0.1
    and min(mm) > RESERVE * 1000
    and mm[-1] - min(mm) > 20
)
results.append(result)
(dest / "limits.json").write_text(json.dumps(results, indent=2))
