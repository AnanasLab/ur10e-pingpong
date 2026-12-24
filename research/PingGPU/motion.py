"""Independent native reference executions. Each trace records commanded inputs and resulting frames."""

import numpy as np
import json, sys


def inputs():
    from rig import P, Q, configure, cameras
    from drive import Task, issue, tool, read
    from channel import Channel
    from design import schedules, release

    configure()
    out = []
    with Task(False, width=0.0285, d=25) as s:
        s.e.capture_enabled = False
        c = s.e.controller
        for i in range(12):
            seed = 30711 + i
            rng = np.random.default_rng(seed)
            phase = rng.uniform(0, 6.28, 5)
            row = release(seed)
            row[6] = 0.32 + 0.015 * i
            obs = s.reset(row[4:7], row[7:13])
            channel = Channel(schedules(seed, "random")[1])
            cmd = obs["q"]
            trace = []
            for j in range(256):
                a = np.array([0, 0, 1.45, 0, 0]) + np.array(
                    [0.073, 0.058, 0.13, 0.05, 0.04]
                ) * np.sin(phase + j * np.array([0.051, 0.036, 0.08, 0.03, 0.055]))
                q = issue(c, obs, j + 1, a[2], a[3:], a[:2])
                channel.put(j * 8, q)
                packet = channel.sample(j * 8)
                if packet is not None:
                    cmd = packet[1]
                obs = s.e.step(cmd, s.width)
                stamp, time = channel.history[-1][:2]
                F, R = s.face()
                trace.append(
                    (
                        a,
                        (time - stamp) / 1000,
                        obs["q"],
                        tool(c) - P,
                        -c.frames["tool0"][:3, 1],
                        cameras(c.frames)["wrist"],
                        F - P,
                        R[:, 2],
                        int(s.e.blocked),
                    )
                )
            out.append(list(map(np.stack, zip(*trace))))
    np.savez_compressed(
        "motion.npz",
        **dict(zip("act lag q p n cam face normal blocked".split(), map(np.stack, zip(*out)))),
    )


def run(device, tf32=False):
    import torch as t
    from fast import Arm, rhythm, D

    t.backends.cuda.matmul.allow_tf32 = tf32
    t.set_num_threads(1)
    f = np.load("motion.npz")
    batch, steps = f["lag"].shape
    make = lambda x: t.as_tensor(x, device=device, dtype=t.float32)
    arm = Arm(batch, device)
    F = arm.fk(arm.q)
    result = []
    for j in range(steps):
        tick = t.full((batch, 1), j, device=device, dtype=t.float32)
        F = arm.advance(
            F, make(f["act"][:, j]), rhythm(tick + 1), tick * D, make(f["lag"][:, j : j + 1])
        )
        result.append((arm.q.clone(), F[0], F[1], F[3][:, :, 3] + arm.zero, arm.dq.clone()))
    q, p, n, cam, dq = [t.stack(v, dim=1).cpu().numpy() for v in zip(*result)]

    def distance(a, b):
        return np.linalg.norm(a - b, axis=-1) * 1000

    def angle(a, b):
        a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        b = b / np.linalg.norm(b, axis=-1, keepdims=True)
        return 2 * np.degrees(np.arcsin(np.clip(np.linalg.norm(a - b, axis=-1) * 0.5, 0, 1)))

    vals = {
        "q_rad": abs(q - f["q"]).max(-1),
        "paddle_mount_mm": distance(p, f["p"]),
        "angle_deg": angle(n, f["n"]),
        "wrist_mm": distance(cam, f["cam"][:, :, :3, 3]),
        "actual_face_mm": distance(p, f["face"]),
        "actual_angle_deg": angle(n, f["normal"]),
    }
    out = dict(
        episodes=batch,
        steps=steps,
        blocked=int(f["blocked"].sum()),
        speed=float(abs(dq).max()),
        acc=float(abs(np.diff(dq, axis=1)).max() / D),
    )
    for k, v in vals.items():
        out[k] = np.percentile(v, [50, 95, 100]).tolist()
    json.dump(out, open("motion-" + device + ("-tf32" if tf32 else "") + ".json", "w"), indent=2)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "inputs":
        inputs()
    else:
        run(sys.argv[1])
