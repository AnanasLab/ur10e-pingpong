import json
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
from sorbonne.model import fk

Q = np.array(json.loads((here / "rally/arm.json").read_text())["q"])
HIT = np.array([0.001741886, -0.0031, 0.36])


def pt(q, arm=HIT):
    u = fk(np.atleast_2d(q), 2)["tool0"]
    return u[:, :3, 3] + u[:, :3, :3] @ arm


TCP = np.array([0.0, 0.0, 0.2405])
