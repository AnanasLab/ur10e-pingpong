"""Sorbonne Lab geometry, empty hand and six actuator inverse dynamics. No robot I/O."""

from functools import lru_cache
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from jog.motion import feedback
from sorbonne.mj import pose
from sorbonne.model import ARM
from sorbonne_control import control as c

from geometry import TCP, Q, here, pt
from motion import trace


@lru_cache(maxsize=5)
def empty(pos):
    root = ET.parse(here / "rally/paper.xml").getroot()
    W = root.find("worldbody")
    for name in ("ball", "racket"):
        W.remove(W.find("body[@name='%s']" % name))
    for k0 in ("contact", "keyframe"):
        root.remove(root.find(k0))
    frames = c.poses(feedback(Q, pos))
    for b in ARM["bodies"]:
        n, p = b["name"], b["parent"]
        if b.get("index") is None and p:
            W.find(".//body[@name='%s']" % n).attrib.update(
                pose(np.linalg.inv(frames[p]) @ frames[n])
            )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mj.MjData(model)
    d.qpos[:] = Q
    mj.mj_forward(model, d)
    mismatch = max(
        max(
            np.max(abs(d.body(n).xpos - T[:3, 3])),
            np.max(abs(d.body(n).xmat.reshape(3, 3) - T[:3, :3])),
        )
        for n, T in frames.items()
    )
    if mismatch > 2e-6 or model.nu != 6 or model.nq != 6:
        raise ValueError(f"Несовпадение геометрии Lab {mismatch}")
    return model


def audit(q, v, a, pos, guard, cap):
    if not 0 <= pos <= 255:
        raise ValueError("Нет данных о положении губок")
    m = empty(pos)
    d = mj.MjData(m)
    limit = m.actuator_ctrlrange[:, 1]
    if not np.isfinite([q, v, a]).all():
        raise ValueError("Некорректная траектория")
    if np.any(abs(v) > c.SPEED[:6] + 1e-8) or np.any(abs(a) > c.ACC[:6] + 1e-7):
        raise ValueError(
            f"Лимит динамики. Скорости {abs(v).max(0)}, ускорения {abs(a).max(0)}"
        )
    tau = np.zeros(6)
    gap = np.ones(2)
    prev = feedback(q[0], pos)
    G = guard.guard
    for i, angle in enumerate(q):
        x = feedback(angle, pos)
        u = np.r_[v[i], 0.0]
        reason = G.path(prev, x) or guard.braking_path(x, u)
        if reason or not G.speed_ok(x, u):
            raise ValueError(f"Шаг {i}, {reason or 'скорость TCP с торможением'}")
        prev = x
        gap = np.minimum(gap, G.inspect(x, 0.2))
        d.qpos[:] = angle
        d.qvel[:] = v[i]
        d.qacc[:] = a[i]
        mj.mj_inverse(m, d)
        if d.ncon:
            raise ValueError("Контакт в модели пустой руки")
        tau = np.maximum(tau, abs(d.qfrc_inverse))
    if np.any(tau >= limit):
        raise ValueError(f"Момент {tau} при пределах {limit}")
    J = pt(q + v * 0.00001, TCP) - pt(q - v * 0.00001, TCP)
    tcp = np.linalg.norm(J, axis=1).max() / 0.00002
    if tcp > cap:
        raise ValueError(f"Скорость TCP {tcp:.4f} выше {cap}")
    return dict(
        gaps_mm=(gap * 1000).tolist(),
        tcp=float(tcp),
        dq=float(abs(v).max()),
        ddq=float(abs(a).max()),
        torque=tau.tolist(),
        limits=limit.tolist(),
        samples=len(q),
    )


def preflight(start, moves, pos, guard, cap):
    q = trace(start, moves)
    q = np.vstack([q[0], q, q[-1]])
    v = np.diff(q, axis=0) / 0.002
    # Interval velocities; boundary accelerations include every reversal.
    return audit(q[1:-1], v[1:], np.diff(v, axis=0) / 0.002, pos, guard, cap)
