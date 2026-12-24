import time
import socket, sys, json
from pathlib import Path
import numpy as np
from .executor import session
from .motion import Planner

io, dest = map(Path, sys.argv[1:])


def connect(port):
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(2)
    s.connect(str(io / str(port)))
    return s


p = Planner()


def test(key):
    time.sleep(0.35)
    log = []
    measured = []

    def keys(r, t):
        if t > 1.5:
            return None
        if 0.28 < t < 0.92:
            return key.split()
        return []

    def record(r, x, v, why):
        log.append(
            (
                r["t"],
                r["q"].tolist(),
                r["v"].tolist(),
                r["tcp"][:3].tolist(),
                r["speed"],
                v.tolist(),
                why,
            )
        )

    try:
        end = session(
            connect,
            3,
            keys,
            record,
            planner=p,
            observe=lambda r: measured.append(r["speed"]),
        )
    finally:
        (dest / (key.replace(" ", "_") + ".json")).write_text(json.dumps(log))
    peak = max(measured)
    dq = np.degrees(end["q"] - np.array(log[0][1]))
    delta = (end["tcp"][:3] - log[0][3]) * 1000
    print(
        key,
        len(log),
        "peak",
        round(peak, 5),
        "joint",
        dq.round(2),
        "tcp",
        delta.round(1),
        set(x[6] for x in log),
        flush=True,
    )
    assert peak < 0.1 and max(abs(end["v"])) < 0.001 and not end["running"]
    if key[-1] in "123456":
        i = int(key[-1]) - 1
        assert (
            dq[i] * (-1 if "shift" in key else 1) > 1
            and max(abs(np.delete(dq, i))) < 0.1
        )
    elif key in "adwsrf" or key == "shift r":
        i = "dwr".index(key[-1]) if key[-1] in "dwr" else "asf".index(key[-1])
        assert delta[i] * (1 if key[-1] in "dwr" else -1) > 4
    else:
        assert max(abs(dq)) > 1 and np.linalg.norm(delta) < 1
    return dict(
        key=key,
        ticks=len(measured),
        samples=len(log),
        peak=peak,
        dq=dq.tolist(),
        delta=delta.tolist(),
        final=float(max(abs(end["v"]))),
    )


try:
    results = [
        test(k)
        for k in (
            "1",
            "shift 1",
            "2",
            "shift 2",
            "3",
            "shift 3",
            "4",
            "shift 4",
            "5",
            "shift 5",
            "6",
            "shift 6",
            "r",
            "f",
            "d",
            "a",
            "s",
            "w",
            "up",
            "down",
            "left",
            "right",
            "e",
            "q",
            "shift r",
        )
    ]
    (dest / "metrics.json").write_text(json.dumps(results, indent=2))
finally:
    p.close()
