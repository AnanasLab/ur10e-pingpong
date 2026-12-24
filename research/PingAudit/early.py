"""Bayesian state of ONE free flight, recalculated using only delivered observations.
Units are m, s, pixel centres in the oriented image. No robot interface.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

if __package__:
    from .experiment import lens
else:
    from experiment import lens
G = np.array([0.0, 0.0, -9.81])


@dataclass(frozen=True)
class Noise:
    # Extra uncertainty, beyond that measured on the validation set.
    camera_px: float = 0.0  # scalar or (camera, axis) array
    clock_s: float = 0.0
    jitter_s: float = 0.0
    detection_px: float = 0.0


def calibration(path=Path(__file__).with_name("calibration.csv")):
    rows = np.loadtxt(path, skiprows=1, delimiter=",")
    assert set(rows[:, 0]) == set(range(36, 40))
    vals = [rows[rows[:, 1] == j, -2:] for j in range(3)]
    return np.array([v.mean(0) for v in vals]), np.array([np.cov(v.T) for v in vals])


def session_offsets(path=Path(__file__).with_name("calibration.csv")):
    """Conservative sensitivity check. SD of episode means also contains sampling noise."""
    a = np.loadtxt(path, skiprows=1, delimiter=",")
    means = np.array(
        [[a[(a[:, 0] == i) & (a[:, 1] == j), -2:].mean(0) for j in range(3)] for i in range(36, 40)]
    )
    return means.std(0, ddof=1)


def bearings(obs, offset):
    j = np.array([q["j"] for q in obs], int)
    ts = np.array([q["t"] for q in obs])
    T = np.array([q["T"] for q in obs])
    uv = np.array([q["uv"] for q in obs]) - offset[j]
    # First-order pixel covariance propagation through lens distortion.
    eps = 0.1
    xy = np.empty((len(j), 5, 2))
    for c in range(3):
        mask = j == c
        if not np.any(mask):
            continue
        K, D = lens(c, (640, 480) if c else (424, 240))
        p = uv[mask, None, :] + np.array([[0, 0], [eps, 0], [-eps, 0], [0, eps], [0, -eps]])
        xy[mask] = cv.undistortPoints(p.reshape(-1, 1, 2), K, D).reshape(-1, 5, 2)
    J = np.stack([xy[:, 1] - xy[:, 2], xy[:, 3] - xy[:, 4]], 2) / (2 * eps)
    return j, ts, T[:, :3, 3], T[:, :3, :3], xy[:, 0], J


def available(observations, now, trim=True):
    return [
        q
        for q in observations
        if q["arrive"] <= now and q["t"] <= now and (not trim or q["edge"] >= 1.5)
    ]


def ray_array(obs, bias):
    j, t, C, R, u, _ = bearings(obs, bias)
    ray = np.einsum("nij,nj->ni", R, np.c_[u, np.ones(len(t))])
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    return np.c_[t, j, C, ray, [q["arrive"] for q in obs]]


def startup(observations, now, calib, noise=Noise(), lag=0.070, trim=True, correct=True):
    obs = available(observations, now, trim)
    if len(obs) < 3:
        return
    offsets, cov = calib
    j, t, C, R, u, J = bearings(obs, offsets if correct else np.zeros_like(offsets))
    if len(np.unique(j)) < 2 or np.ptp(t) < 0.011:
        return
    tau = t.mean()
    dt = t - tau
    B = R[:, :, :2].transpose(0, 2, 1) - u[:, :, None] * R[:, None, :, 2]
    A = np.concatenate([B, dt[:, None, None] * B], 2)
    grav = 0.5 * G * dt[:, None] ** 2
    y = np.einsum("nij,nj->ni", B, C - grav)
    # Each frame of a camera shares two unknown pixel offsets and a clock error.
    base = (cov + np.eye(2) * noise.detection_px**2)[j]
    shared_sigma = np.broadcast_to(noise.camera_px, (3, 2))
    systematic = np.any(shared_sigma > 0) or noise.clock_s > 0
    dim = 15 if systematic else 6
    prior = np.r_[1 / np.array([0.030, 0.030, 0.8, 0.0675, 0.0675, 4.0]) ** 2, np.ones(dim - 6)]
    est = np.zeros(dim)
    # Initialize from ridge-regularized ray constraints so mixed exposure pairs need no release clock.
    a=A.reshape(-1,6)
    est[:6]=np.linalg.solve(a.T@a + np.diag(prior[:6])*(.001**2),np.einsum('ij,i->j',a,y.ravel()))
    for _ in range(3):
        pos = est[:3] + dt[:, None] * est[3:6] + grav
        vel = est[3:6] + dt[:, None] * G
        depth = np.einsum("ni,ni->n", pos - C, R[:, :, 2])
        if depth.min() < 0.08:
            return
        proj = depth[:, None, None] * J
        speed = np.einsum("nij,nj->ni", B, vel)
        S = np.einsum("nij,njk,nlk->nil", proj, base, proj)
        S += noise.jitter_s**2 * speed[:, :, None] * speed[:, None, :]
        H = A
        if systematic:
            U = np.concatenate(
                [proj * shared_sigma[j, None, :], -speed[:, :, None] * noise.clock_s], axis=2
            )
            shared = (np.eye(3)[j, None, :, None] * U[:, :, None, :]).reshape(len(obs), 2, 9)
            H = np.concatenate([A, shared], 2)
        L = np.linalg.cholesky(S)
        # Whiten each 2D equation, then cap the influence of outlying centres.
        eq = np.linalg.solve(L, np.concatenate([H, y[:, :, None]], axis=2))
        M = eq[:, :, :dim].reshape(-1, dim)
        b = eq[:, :, dim].ravel()
        residual = np.linalg.norm((np.einsum("ij,j->i", M, est) - b).reshape(-1, 2), axis=1)
        w = np.repeat(np.minimum(1.0, 3.0 / np.maximum(residual, 1e-10)), 2)
        normal = np.einsum("ni,nj,n->ij", M, M, w) + np.diag(prior)
        est = np.linalg.solve(normal, np.einsum("ni,n,n->i", M, b, w))
    residual = np.linalg.norm((np.einsum("ij,j->i", M, est) - b).reshape(-1, 2), axis=1)
    if np.median(residual) > 5.0 or np.linalg.norm(est[3:5]) > 0.65:
        return
    P = np.linalg.inv(normal)[:6, :6]

    def state(s):
        h = s - tau
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * h
        return F @ est[:6] + np.r_[G * 0.5 * h * h, G * h], F @ P @ F.T

    live, live_cov = state(now)
    act, act_cov = state(now + lag)
    p = est[:3]
    v = est[3:6]
    discr = v[2] ** 2 + 2 * 9.81 * (p[2] - 0.020)
    if discr < 0:
        return
    fly = (v[2] + np.sqrt(discr)) / 9.81
    if tau + fly < now + lag:
        return
    return dict(
        position=act[:3],
        velocity=act[3:],
        covariance=act_cov,
        now_position=live[:3],
        now_velocity=live[3:],
        now_covariance=live_cov,
        age=now - max(t),
        return_xy=p[:2] + v[:2] * fly,
        return_time=tau + fly,
        counts=np.bincount(j, minlength=3),
    )
