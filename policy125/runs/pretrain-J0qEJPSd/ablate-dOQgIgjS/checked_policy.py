"""Paired native Sorbonne validation of the transferred 40-input policies. No hardware."""

import csv, json, os, sys
import numpy as np
import multiprocessing as mp
from simworker import Scene
from rig import Q


class Validate(Scene):
    def reset(self):
        self.previous = [float(x[0]) for x in self.task.touch]
        super().reset()


def action(m, x, s):
    if not m:
        return np.zeros(5)
    inputs = np.r_[x[:21], x[27:], 4 * (s.obs["q"] - Q), 2 * s.obs["dq"]].astype("f")
    for j in (0, 2, 4):
        out = np.einsum('ij,j->i',m[str(j) + ".weight"],inputs) + m[str(j) + ".bias"]
        assert np.isfinite(out).all()
        inputs = np.tanh(out)
    return out[:5]


