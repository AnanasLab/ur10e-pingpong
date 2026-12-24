"""One fixed vertical test in the ping-pong frame. Units are m, s, rad."""

from dataclasses import dataclass
from math import atan, atanh, ceil, exp, expm1, sqrt

import numpy as np
from jog.motion import REACTION, REF, RESERVE, SELF
from sorbonne_control import control as c

from geometry import TCP, Q, pt

g, k, h, e = 9.81, 0.1117, 0.30, 0.78
up = sqrt(g / k * expm1(2 * k * h))
down = sqrt(g / k * (1 - exp(-2 * k * h)))
speed = (up - e * down) / (1 + e)
period = (atan(up * sqrt(k / g)) + atanh(down * sqrt(k / g))) / sqrt(g * k)
# Align vertical speed at the virtual racket centre. Use shoulder, elbow and wrist.
J = (pt(Q + np.eye(6) * 1e-6) - pt(Q)).T * 1e6
direction = np.zeros(6)
direction[3] = -0.282
direction[1:3] = np.linalg.solve(J[1:, 1:3], [0.0, speed] - J[1:, 3] * direction[3])
RAMP = 0.108
HALF = period / 2
OFFSET_Q = direction * (HALF - RAMP) / 2


@dataclass
class Move:
    to: np.ndarray
    a: float
    v: float


def swings(count):
    v = max(abs(direction))
    return (
        [Move(Q - OFFSET_Q, 0.65, 0.1)]
        + [
            Move(Q + sign * OFFSET_Q, v / RAMP, v)
            for i in range(2 * count - 1)
            for sign in [(-1) ** i]
        ]
        + [Move(Q, 0.65, 0.1)]
    )


def approach(start):
    delta = Q - start
    dist = max(abs(delta))
    if dist < 0.002:
        return []
    ts = np.linspace(0, 1, 1001)
    gain = (
        np.linalg.norm(
            np.diff(pt(start + ts[:, None] * delta, TCP), axis=0), axis=1
        ).max()
        * 1000
        / dist
    )
    v = min(0.17, 0.95 * REF / max(0.001, gain))
    return [Move(Q, min(0.5, v * 3), v)]


def trace(start, moves):
    q = [start]
    for m in moves:
        d = m.to - q[-1]
        l = max(abs(d))
        v = min(m.v, sqrt(m.a * l))
        t = v / m.a
        T = t + l / v
        a = np.arange(1, ceil(T / 0.002) + 1) * 0.002
        b = np.minimum(a, np.maximum(0, T - a))
        z = np.where(b < t, 0.5 * m.a * b * b, v * (b - 0.5 * t))
        q.extend(q[-1] + (np.where(a < T / 2, z, l - z) / l)[:, None] * d)
    return np.array(q)


def controller():
    return c.Controller(
        guard=c.Guard(stand_margin=RESERVE, self_margin=SELF), reaction_s=REACTION
    )
