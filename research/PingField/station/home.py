"""Slow repositioning used only on a confirmed setup or between calibration trials."""
from copy import copy
import time
import numpy as np
from adapter import Q, Planner, vector, START_TOL

RETURN_STEPS = 100  # 0.8 s at 125 Hz
RETURN_ENVELOPE = 0.021  # rad, unchanged from the single-stroke implementation


def dist(a, b=Q):
    return np.max(abs(np.asarray(a) - b))


class Return(Planner):
    def __init__(self, expected, *, rally=False):
        super().__init__()
        self.expected = expected
        # A recorded rally may end farther away. Keep the same maximum
        # reference slope and restrict travel to the verified start-to-Q path.
        self.extent = RETURN_ENVELOPE
        if rally:
            self.extent = min(.075, max(self.extent, dist(expected) + START_TOL))
        self.steps = int(np.ceil(RETURN_STEPS * (self.extent / RETURN_ENVELOPE)))

    def reset(self, x):
        if dist(x[:6], self.expected) > START_TOL or dist(x[:6]) > self.extent:
            raise RuntimeError('Поза изменилась до возврата')
        super().reset(x)
        self.start = x.copy()
        self.n = 0

    def drive(self, x, dq, keys, *, deadline=None, publish=None):
        c = self.controller
        if dist(x[:6]) > self.extent or dist(x[:6], c.x[:6]) > .008:
            raise RuntimeError('Return tracking error')
        why = c.braking_path(x, vector(np.r_[dq, 0.]))
        if why:
            raise RuntimeError(why)
        p = copy(c)
        z = min(1., (self.n + 1) / self.steps)
        target = self.start.copy()
        target[:6] += (Q - target[:6]) * z*z*(3-2*z)
        p.step(target, deadline=deadline)
        if p.why or abs(p.x[6] - self.start[6]) > 1e-10 or dist(p.x[:6]) > self.extent:
            raise RuntimeError(p.why or 'Return envelope')
        goal = self._checked_goal(x, p)
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Return deadline')
        if publish is not None and not publish(goal, deadline=deadline):
            raise TimeoutError('RTDE deadline')
        c.commit(p.v, p.why)
        self.n += 1
        return goal


def preview_home(start, pos):
    from adapter import feedback
    p = Return(start, rally=True)
    try:
        p.reset(feedback(start, pos))
        for _ in range(p.steps):
            p.drive(p.controller.x, p.controller.v[:6], True)
        if dist(p.controller.x[:6]) > START_TOL:
            raise RuntimeError('Нет рассчитанного пути в исходную позу')
    finally:
        p.close()
