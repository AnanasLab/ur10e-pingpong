"""Isolate TF32 in the simulator graph. Keep network and optimizer in the same FP32 mode."""

import os

os.environ["PING_KIN"] = "1"
from pilot import Batch, net, step, t, np, json, time
from arm import Arm
from motion import run

N = 4096


def make(use, n=N, seed=91261):
    t.backends.cuda.matmul.allow_tf32 = use
    b = Batch(n, seed=seed)
    t.backends.cuda.matmul.allow_tf32 = False
    return b


@t.no_grad()
def roll(use, seed=91261):
    model = net()
    with np.load("kin-projection-48.npz") as z:
        model.load_state_dict({k: t.tensor(v) for k, v in z.items()})
    b = make(use, seed=seed)
    n = N
    x = b.env.obs
    live = t.ones(n, 1, device="cuda")
    length = live * 0
    first = b.env.body.clone()
    poses = []
    for i in range(384):
        x, r, d, h, L, g = b.step(model(x)[:, :5])
        if i < 13:
            poses.append(b.env.body[:, 9:12].clone())
        length.add_(live * h)
        live.mul_(1 - d)
    return [q.cpu().numpy() for q in (first, t.stack(poses), length, live)]


def main():
    data = {}
    static = []
    for use in [False, True]:
        run("cuda", use)
        with np.load("arm_reference.npz") as z:
            arm = Arm(len(z["q"]), "cuda")
            p = arm.fk(t.tensor(z["q"], dtype=t.float32, device="cuda"))[0].cpu().numpy()
            static.append(
                dict(
                    tf32=use,
                    axisMax_mm=float(abs(p - z["p"]).max() * 1000),
                    l2_mm=np.percentile(
                        np.linalg.norm(p - z["p"], axis=1) * 1000, [50, 95, 100]
                    ).tolist(),
                )
            )
    print("static", static, flush=True)
    data["static"] = static
    assert static[1]["axisMax_mm"] > 10 * static[0]["axisMax_mm"]
    t.backends.cuda.matmul.allow_tf32 = False
    results = []
    for seed in (91261, 87602):
        a, b, l, c = roll(False, seed)
        A, B, L, C = roll(True, seed)
        assert np.array_equal(a, A)
        if seed == 91261:
            a2, b2, l2, c2 = roll(False, seed)
            assert np.array_equal(b, b2) and np.array_equal(l, l2)
        dif = (L - l).ravel()
        r = dict(
            seed=seed,
            n=N,
            fp32=float(l.mean()),
            tf32=float(L.mean()),
            more=int((dif > 0).sum()),
            less=int((dif < 0).sum()),
            same=int((dif == 0).sum()),
            fp32_5=int((l >= 5).sum()),
            tf32_5=int((L >= 5).sum()),
            censored=int(c.sum() + C.sum()),
            first208ms_mm=np.percentile(
                np.linalg.norm(b - B, axis=2) * 1000, [50, 95, 100]
            ).tolist(),
        )
        print("paired", r, flush=True)
        results.append(r)
    data["paired"] = results
    json.dump(data, open("precision.json", "w"), indent=2)
    jobs = []
    for u in (False, True):
        b = make(u)
        t.manual_seed(7116)
        m = net()
        o = t.optim.Adam(m.parameters(), lr=0.0004, eps=1.0e-5, fused=True)
        for _ in range(2):
            step(b, m, o)
        jobs.append((b, m, o))
    tests = []
    for k in [0, 1, 1, 0, 1, 0, 0, 1]:
        t.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(6):
            step(*jobs[k])
        t.cuda.synchronize()
        wall = time.perf_counter() - start
        row = dict(tf32=bool(k), seconds=wall, transitions=6 * 64 * N, rate=6 * 64 * N / wall)
        tests.append(row)
        print(row, flush=True)
    data["speed"] = tests
    json.dump(data, open("precision.json", "w"), indent=2)


with t.cuda.stream(t.cuda.Stream()):
    main()
