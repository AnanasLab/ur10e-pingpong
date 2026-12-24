"""Stand motion handoff. Never retry a launch, abort immediately on another program."""
import numpy as np
from adapter import START_TOL, Q
import time


def wait_idle(link, count, expected, stop):
    # Same 50 idle samples as Link.begin, before publishing or starting URScript.
    # A transient measured speed restarts this window within the existing 1 s stop budget.
    previous = None
    stable = 0
    deadline = time.monotonic()+1.
    peak = 0.
    while stable < count:
        row = link.sample()
        if stop():
            raise RuntimeError("STOP")
        if row["running"]:
            raise RuntimeError("На UR уже выполняется программа")
        if previous is not None and not 0 < row["t"]-previous <= .01:
            raise TimeoutError("Пропуск RTDE до запуска")
        previous = row["t"]
        if np.max(np.abs(row["q"]-expected)) > START_TOL:
            raise RuntimeError("Перед запуском изменилась поза")
        v = max(abs(row["v"]))
        peak = max(peak, v)
        stable = stable+1 if v<=.001 else 0
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Нет покоя при передаче управления, пик {peak:.6g} рад/с")
    return row
