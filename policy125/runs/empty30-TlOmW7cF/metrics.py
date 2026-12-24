import numpy as np

from geometry import Q, pt
from motion import down, e, g, k, speed


def measure(rows):
    t, q, v = rows[:, 0], rows[:, 1:7], rows[:, 7:13]
    z = pt(q)[:, 2] - pt(Q)[0, 2]
    dz = (pt(q + v * 0.00001)[:, 2] - pt(q - v * 0.00001)[:, 2]) / 0.00002
    ids = np.flatnonzero((z[:-1] < 0) & (z[1:] >= 0) & (dz[:-1] > 0.5 * speed))
    times = []
    vz = []
    amplitudes = []
    for i in ids:
        w = -z[i] / (z[i + 1] - z[i])
        times.append(t[i] + w * (t[i + 1] - t[i]))
        vz.append(dz[i] + w * (dz[i + 1] - dz[i]))
        amplitudes.append(np.ptp(z[abs(t - times[-1]) < 0.17]) * 1000)
    out = (1 + e) * np.array(vz) + e * down
    return dict(
        count=len(ids),
        hit_vz=vz,
        heights_cm=(np.log1p(out * out * k / g) / (2 * k) * 100).tolist(),
        t_ms=(1000 * np.diff(times)).tolist(),
        span_mm=amplitudes,
        peak_tcp=rows[:, 13].max(),
        peak_dq=abs(v).max(),
        peak_ddq=(abs(np.diff(v, axis=0)) / np.diff(t)[:, None]).max(),
        peak_az=(abs(np.diff(dz)) / np.diff(t)).max(),
        max_gap_ms=1000 * np.diff(t).max(),
        end_rad=abs(q[-1] - Q).max(),
    )


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        r = np.load(p)
        print(p, measure(r))
        for n in (1, 4, 10, 20):
            a = abs(r[n:, 7:13] - r[:-n, 7:13]) / (r[n:, 0] - r[:-n, 0])[:, None]
            print(n, np.round(a.max(0), 3))
