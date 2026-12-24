"""Export the original simulation geometry and test states only."""

import json, numpy as np
from rig import configure, P, Q, ctrl, cameras
from sorbonne.model import LINKS
from drive import OFF, tool, jac, issue
from types import SimpleNamespace


def export():
    C = configure()
    L = ctrl.poses(ctrl.target(Q, 0.0285))
    rec = dict(
        q=Q.tolist(),
        zero=P.tolist(),
        offset=OFF.tolist(),
        links=[item[2].tolist() for item in LINKS[:9]],
        axes=[item[-1].tolist() for item in LINKS[1:7]],
        wrist=np.linalg.solve(L["tool0"], C["wrist"]).tolist(),
    )
    open("arm.json", "w").write(json.dumps(rec, indent=2))
    rng = np.random.default_rng(25416)
    vals = []
    for _ in range(512):
        q = Q + rng.uniform(-0.18, 0.18, 6)
        dq = rng.uniform(-0.14, 0.14, 6)
        c = SimpleNamespace(frames=ctrl.poses(ctrl.target(q, 0.0285)))
        A = rng.uniform(-0.05, 0.05, 5)
        step = int(rng.integers(1, 132))
        A[2] += 1.45
        goal = issue(c, dict(q=q, dq=dq), step, A[2], A[3:], A[:2])
        vel = ctrl.approach(goal - q, 0.75, 2.0)
        predicted = dq + (vel - dq) / max(1, np.max(np.abs(vel - dq)) / 0.024)
        vals.append(
            (
                q,
                dq,
                A,
                step,
                tool(c) - P,
                -c.frames["tool0"][:3, 1],
                jac(c),
                cameras(c.frames)["wrist"],
                goal,
                predicted,
            )
        )
    np.savez(
        "arm_reference.npz",
        **dict(zip("q dq A step p n J T goal predicted".split(), map(np.stack, zip(*vals)))),
    )


if __name__ == "__main__":
    export()
