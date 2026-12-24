"""CPU checks for delivered files, causality, masks, and a native kinematic reference."""

import csv, json, hashlib
import numpy as np
import torch as t
from pathlib import Path
from arm import verify
from fast import Fast
from camera import estimate

t.set_num_threads(1)
assert (
    hashlib.sha256(Path("best.pt").read_bytes()).hexdigest()
    == Path("best.sha256").read_text().split()[0]
)
verify()
for kin in (True, False):
    x = Fast(64, "cpu", kin=kin)
    zero = t.zeros(64, 5)
    for step in range(80):
        output = x.step(zero)
        assert all(t.isfinite(tensor).all() for tensor in output)
        if step < 3:
            assert not output[5].any()
    assert x.obs.shape[1] == (40 if kin else 28)
    for kind in ("projection", "xyz"):
        with np.load(("kin-" if kin else "") + kind + "-48.npz") as a:
            assert a["0.weight"].shape == (128, x.obs.shape[1])
            assert all(np.isfinite(w).all() for w in a.values())
h = t.zeros(2, 10, 5)
h[:, :, 3] = t.arange(10) * 0.016
h[:, :, 4] = h[:, :, 3] + 0.08
h[:, :, 2] = 0.40 - 4.905 * h[:, :, 3].square()
now = t.full((2, 1), 0.16)
before = estimate(h, now)
assert before[0].all()
h[:, :, :3][h[:, :, 4] > 0.16] = 99
after = estimate(h, now)
for a, b in zip(before, after):
    t.testing.assert_close(a, b)
doc = json.loads(Path("precision.json").read_text())
assert sum(q["same"] + q["more"] + q["less"] for q in doc["paired"]) == 8192
assert len(list(csv.DictReader(open("native.csv")))) == 384
print("reference poses, checkpoint dimensions, finite states and future packet exclusion passed")
