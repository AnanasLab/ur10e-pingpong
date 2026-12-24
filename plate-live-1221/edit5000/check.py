"""Recount peaks in each camera track without opening the robot or overwriting data."""
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks

HERE = Path(__file__).resolve().parent
data = np.fromfile(HERE / "data/detections.bin", dtype=np.float64).reshape(-1, 19)
with (HERE / "data/right.csv").open() as src:
    next(src)
    start = float(next(src).split(",")[2])


def contacts(camera):
    t = data[:, 1+camera] - start
    y = data[:, 5+camera*5]
    good = data[:, 8+camera*5] > .5
    grid = np.arange(0, t[-1], 1/60)
    track = np.interp(grid, t[good], y[good])
    smooth = np.convolve(np.pad(track, 2, mode="edge"), np.ones(5)/5, "valid")
    peaks, _ = find_peaks(smooth, distance=17, prominence=40)
    result = []
    for peak in peaks:
        lo, hi = np.searchsorted(t, grid[peak] + np.array([-.06, .06]))
        result.append(t[lo + np.argmax(np.where(good[lo:hi], y[lo:hi], -1))])
    return np.array(result)


left, right = contacts(1), contacts(2)
recorded = np.loadtxt(HERE / "hits.txt")
timeline = np.loadtxt(HERE / "timeline.csv", delimiter=",")
assert len(left) == len(right) == len(recorded) == 5222
np.testing.assert_allclose(recorded, right, rtol=0, atol=5.1e-9)
assert np.diff(right).min() > .35
assert np.all(np.diff(timeline[:, -1]) >= 0) and timeline[-1,-1] == len(right)
print(f"Left {len(left)}, right {len(right)}, median difference {np.median(abs(left-right))*1000:.2f} ms")
