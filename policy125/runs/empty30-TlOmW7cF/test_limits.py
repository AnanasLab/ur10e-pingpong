"""Offline negative cases and prompt boundaries. No robot I/O."""

from contextlib import closing
from pathlib import Path
import numpy as np
from motion import Move, swings, controller
from geometry import Q
from empty import HOME, trial
from validate import preflight


def never(*args, **kw):
    raise AssertionError("cancelled motion attempted")


with closing(controller()) as guard:
    for label, q, ask in [("cancel approach", HOME, ""), ("cancel series", Q, "x")]:
        assert (
            trial(4, guard, lambda: (3, q), never, lambda prompt: ask, Path("."))
            is None
        )
        print("ok", label)
    for reason, path in [
        ("accel", [Move(swings(4)[0].to, 3.8, 0.1)]),
        ("speed", [Move(Q + np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]), 2.95, 0.52)]),
        ("angle", [Move(Q - np.array([0.0, 0.0, 0.0, 0.0, 0.0, 3.2]), 1.0, 0.45)]),
    ]:
        try:
            preflight(Q, path, 3, guard, guard.guard.tcp_limit)
        except ValueError as err:
            print(reason, str(err)[:85])
        else:
            raise AssertionError(reason)
