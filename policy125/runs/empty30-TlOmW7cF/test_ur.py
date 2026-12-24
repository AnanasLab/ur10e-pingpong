"""URSim only, no route to hardware. Reuse the production CLI trial and RTDE path."""

import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from jog.executor import Link

from empty import trial
from motion import Q, controller, swings
from native import execute, pause, simulate
from validate import audit


def verify(path, pos, guard, limit):
    rows = np.load(path)
    vel = rows[:, 7:13]
    accel = (
        np.diff(vel, axis=0, prepend=vel[:1])
        / np.diff(rows[:, 0], prepend=rows[0, 0] - 0.002)[:, None]
    )
    return audit(rows[:, 1:7], vel, accel, pos, guard, limit)


def run(io, dest, guard):
    connect = simulate(io)

    def state():
        # Same read-only recipe and virtual-UR handshake as the Lab jog simulator.
        import struct

        from jog.executor import FIELDS

        with connect(30004) as conn, conn.makefile("rb") as stream:
            link = Link.__new__(Link)
            link.socket = conn
            link.f = stream
            link.baseline = None
            assert link.ask(b"V", bytes([0, 2])) == bytes([1])
            link.ask(b"v")
            link.out = link.ask(b"O", struct.pack(">d", 500.0) + FIELDS)[0]
            assert link.ask(b"S") == bytes([1])
            for _ in range(50):
                r = link.sample()
            pause(link)
            return r

    def read():
        return pos, state()["q"]

    results = {}
    for n, pos in [(4, 3), (3, 128), (5, 225)]:
        path = dest / str(n)
        path.mkdir()
        answers = iter(["GO", ""] if n == 4 else [""])

        def ask(prompt):
            print(prompt)
            return next(answers)

        m = trial(n, guard, read, connect, ask, path)
        if n == 4:
            results["approach"] = verify(path / "approach.npy", pos, guard, 0.10)
        results[n] = dict(
            metrics=m,
            actual=verify(path / "series.npy", pos, guard, guard.guard.tcp_limit),
        )
        (dest / "report.json").write_text(json.dumps(results, indent=2))
    stop = dest / "STOP"

    class Trigger:
        def exists(self):
            if not hasattr(self, "at"):
                self.at = 0
            self.at += 1
            if self.at == 310:
                stop.touch()
            return stop.exists()

    try:
        execute(
            connect,
            pos,
            Q,
            swings(5),
            guard.guard.tcp_limit,
            dest / "interrupt.npy",
            guard,
            [Trigger()],
        )
    except InterruptedError:
        print("Injected STOP")
    else:
        raise AssertionError("STOP ignored")
    r = state()
    if r["state"] != 7 or r["running"] or max(abs(r["v"])) > 0.001:
        raise RuntimeError(str(r))
    print("STOP confirmed", r["state"])
    (dest / "complete").write_text("approach + 4/3/5 + STOP\n")


if __name__ == "__main__":
    with closing(controller()) as guard:
        run(*map(Path, sys.argv[1:]), guard)
