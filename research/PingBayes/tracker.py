"""One free flight, using the dicts returned by PingNano.PingDetector."""

import numpy as np

if __package__:
    from .estimator import Noise, calibration, estimate, session_offsets
else:
    from estimator import Noise, calibration, estimate, session_offsets

CAMERAS = ("wrist", "left", "right")
ZERO = (0.1, -1.03, 0.16)


class Tracker:
    """All times in seconds in the same clock. Output frame has its origin at zero."""

    def __init__(self, zero=ZERO, noise=Noise(), blocks=False, calibration_path=None):
        self.zero = np.asarray(zero, dtype=float).reshape(3)
        args = [] if calibration_path is None else [calibration_path]
        self.calib = calibration(*args)
        self.noise = noise
        if blocks:
            self.noise = Noise(
                np.hypot(noise.camera_px, session_offsets(*args)),
                noise.clock_s,
                noise.jitter_s,
                noise.detection_px,
            )
        self.reset()

    def reset(self, hit_time_s=-np.inf):
        """At a known hit remove the previous arc, retaining already received new frames."""
        self.begin = float(hit_time_s)
        old = getattr(self, "_frames", {})
        self._frames = (
            {k: q for k, q in old.items() if q["t"] > self.begin}
            if np.isfinite(self.begin)
            else {}
        )

    def add(self, box, arrival_s, world_from_camera):
        """world_from_camera is the 4x4 optical camera pose at the exposure midpoint."""
        j = CAMERAS.index(box["camera"])
        t = float(box["exposure_s"])
        key = j, t
        if key in self._frames or t <= self.begin or box["touches_edge"]:
            return False
        uv = np.asarray((box["u"], box["v"]), dtype=float)
        T = np.array(world_from_camera, dtype=float, copy=True)
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise ValueError("expected a finite 4x4 camera pose")
        if (
            not np.all(np.isfinite([t, arrival_s, *uv, box["confidence"]]))
            or box["confidence"] < 0.25
        ):
            return False
        T[:3, 3] -= self.zero
        self._frames[key] = dict(t=t, j=j, arrive=float(arrival_s), uv=uv, T=T, edge=np.inf)
        return True

    def forecast(self, now_s, lag_s=0.070):
        """None on insufficient geometry, inconsistent data, or if contact is too close."""
        if not np.isfinite([now_s, lag_s]).all() or lag_s < 0:
            raise ValueError("finite current time and a nonnegative finite lag required")
        return estimate(self._frames.values(), now_s, self.calib, self.noise, lag=lag_s)
