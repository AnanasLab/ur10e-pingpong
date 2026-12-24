"""Fit an asynchronous set of rays to a short ballistic flight. SI, seconds, no truth input."""

import numpy as np

GRAV = np.array([0.0, 0.0, -9.81])


def disp(v, t, k):
    # Simpson approximation for integrated velocity-dependent drag
    t = np.asarray(t).reshape(-1, 1)
    vm = v + GRAV * t * 0.5
    return (
        0.5
        * t
        * t
        * (
            GRAV
            - k * (v * np.linalg.norm(v) + 2 * vm * np.linalg.norm(vm, axis=1)[:, None]) / 3.0
        )
    )


def forward(p, v, t, k=0.12):
    # integration in roughly 10 ms steps
    n = 1 + int(abs(t) * 100)
    dt = t / n
    q = p.copy()
    w = v.copy()
    for _ in range(n):
        a = GRAV - k * np.linalg.norm(w) * w
        q = q + dt * (w + 0.5 * dt * a)
        w = w + dt * a
    return q, w


def fit(rays, k=0.12):
    # [exposure, camera id, origin XYZ, unit ray XYZ, arrival]
    if len(rays) < 5 or len(set(rays[:, 1])) < 2 or np.ptp(rays[:, 0]) < 0.028:
        return
    tau = rays[:, 0].mean()
    t = rays[:, 0] - tau
    b = rays[:, 5:8]
    M = np.eye(3) - b[:, :, None] * b[:, None, :]
    A = np.concatenate([M, M * t[:, None, None]], 2).reshape(-1, 6)
    weight = np.ones(len(t))
    v = np.zeros(3)
    for j in range(4):
        dx = disp(v, t, k if j else 0)
        y = np.einsum("nij,nj->ni", M, rays[:, 2:5] - dx).flatten()
        W = np.repeat(weight, 3)
        z, _, rank, sv = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)
        if rank < 6 or not np.isfinite(z).all() or np.linalg.norm(z[3:]) > 25:
            return
        v = z[3:]
        err = np.linalg.norm((np.einsum("ij,j->i", A, z) - y).reshape(-1, 3), axis=1)
        weight = np.minimum(1.0, 0.0025 / np.maximum(err, 1.0e-7))
    ok = err < 0.006
    if (
        ok.sum() < 5
        or np.ptp(t[ok]) < 0.028
        or np.linalg.norm(v) > 6
        or len(set(rays[ok, 1])) < 2
    ):
        return
    if np.linalg.norm(v[:2]) > 0.65:
        return
    return tau, z[:3], v, err[ok].mean(), ok


def reject_jumps(rays, k=0.12):
    # Large jumps from a real ball to its shadow are possible when the apex leaves the view.
    # Start with the earliest 10 already delivered points; gate additional rays by reprojection.
    if len(rays) <= 10:
        return rays
    rays = rays[np.argsort(rays[:, 0], kind="stable")]
    seed = fit(rays[:10], k)
    if seed is None:
        return rays
    tau, p, v, err, ok = seed
    t = rays[:, 0] - tau
    vec = p + v * t[:, None] + disp(v, t, k) - rays[:, 2:5]
    gap = np.linalg.norm(np.cross(vec, rays[:, 5:8]), axis=1)
    return rays[gap < 0.020 + 0.15 * abs(t)]


def packet(rays, now, action_lag=0.070, k=0.12, gate=True):
    rays = rays[rays[:, -1] <= now + 1.0e-10]
    if gate:
        rays = reject_jumps(rays, k)
    res = fit(rays, k)
    if res is None:
        return
    tau, p, v, rm, ok = res
    # Predict to actuation, keeping only the descending intersection with z=20 mm.
    pos, vel = forward(p, v, now + action_lag - tau, k)
    if pos[2] < 0.020 and vel[2] < 0:
        return
    X = pos.copy()
    V = vel.copy()
    dt = 0.005
    for n in range(230):
        a = GRAV - k * np.linalg.norm(V) * V
        x = X + dt * (V + 0.5 * dt * a)
        w = V + dt * a
        if w[2] < 0 and x[2] < 0.020:
            f = (X[2] - 0.020) / (X[2] - x[2])
            return dict(
                position=pos,
                velocity=vel,
                return_xy=X[:2] + f * (x - X)[:2],
                return_time=now + action_lag + dt * (n + f),
                age=now - max(rays[ok, 0]),
                counts=np.bincount(rays[ok, 1].astype(int), minlength=3),
                residual_m=rm,
            )
        X, V = x, w
