"""Synchronous comparison. One Sorbonne process per scene, one batched GPU learner."""

import json
import multiprocessing as mp
import subprocess as sp
import sys
import time

import numpy as np

from simworker import run

clock = time.perf_counter


def free():
    v = sp.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()[0]
    return [int(x) for x in v.split(",")] + [
        int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable")))
        // 1024
    ]


def msg(p, header, a=None, length=0):
    p.stdin.write((header + "\n").encode())
    if a is not None:
        p.stdin.write(np.ascontiguousarray(a, "<f4").tobytes())
    p.stdin.flush()
    if length:
        b = p.stdout.read(4 * length)
        if len(b) != 4 * length:
            raise RuntimeError((len(b), p.poll()))
        return np.frombuffer(b, dtype="<f4")
    return p.stdout.readline().decode().strip()


def stats(cs):
    for c in cs:
        c.send("stats")
    return np.sum([c.recv() for c in cs], 0)


def test(cs, mode, p, K, reps, room, out):
    n = len(cs)
    train = mode in ("proxy", "rgb")
    if train:
        assert msg(p, f"init {n} {K} {int(mode == 'rgb')}") == "ready"
    for c in cs:
        c.send(mode)
    X = np.stack([c.recv() for c in cs])
    assert X.shape == (n, 34), X.shape
    a = np.zeros((n, 5), "f")
    if train:
        a = msg(p, "begin", X, n * 5).reshape(n, 5)
    i = 0
    for rep in range(-1, reps):
        before = stats(cs)
        model = detect = update = 0.0
        start = clock()
        for k in range(K):
            for c, ai in zip(cs, a):
                c.send(ai)
            if mode == "rgb" and (i + 1) * 24 // 25 > i * 24 // 25:
                for c in cs:
                    assert c.recv() == 1
                t = clock()
                det = msg(p, "detect", length=n * 9).reshape(n, 3, 3)
                detect += clock() - t
                for c, d in zip(cs, det):
                    c.send(d)
            i += 1
            result = [c.recv() for c in cs]
            if train:
                t = clock()
                xs, r, d = zip(*result)
                data = np.column_stack((np.stack(xs), r, d))
                a = msg(p, "step", data, n * 5).reshape(n, 5)
                model += clock() - t
        if train:
            update, change = map(float, msg(p, "metrics").split())
            assert change > 0
        elapsed = clock() - start
        st = (stats(cs) - before).tolist()
        if mode == "rgb":
            assert st[1] > 0
        row = dict(
            mode=mode,
            room=room,
            n=n,
            rep=rep,
            K=K,
            seconds=elapsed,
            sim=n * K * 0.016,
            x=n * K * 0.016 / elapsed,
            steps_s=n * K / elapsed,
            each=K * 0.016 / elapsed,
            shots=st[0],
            boxes=st[1],
            forecasts=st[2],
            hits=st[3],
            resets=st[4],
            blocked=st[5],
            gpu=free(),
            policy_s=model,
            detect_s=detect,
            update_s=update,
            delta=change if train else 0,
        )
        print(
            "RESULT",
            mode,
            room,
            n,
            rep,
            "x",
            round(row["x"], 2),
            "s",
            round(elapsed, 2),
            "GPU",
            row["gpu"],
            "stats",
            st,
            flush=True,
        )
        out.write(json.dumps(row) + "\n")
        out.flush()


def main():
    room, modes, counts, K, reps, name = sys.argv[1:]
    room = "" if room == "none" else room
    ctx = mp.get_context("forkserver")
    cs = []
    ps = []
    p = None
    print("IDLE", free(), flush=True)
    with open("crops.bin", "wb") as f:
        f.truncate(32 * 3 * 320 * 320 * 3)
    try:
        if {"proxy", "rgb"} & set(modes.split(",")):
            p = sp.Popen(["bash", "gpu.sh"], stdin=sp.PIPE, stdout=sp.PIPE)
            assert p.stdout.readline().strip() == b"loaded"
        with open(name + ".jsonl", "a") as out:
            for n in map(int, counts.split(",")):
                while len(cs) < n:
                    if room and cs:
                        mem, u, ram = free()
                        if mem < 3400 or ram < 5200:
                            print("memory floor", mem, ram, "stopping at", len(cs), flush=True)
                            return
                    c, b = ctx.Pipe()
                    worker = ctx.Process(target=run, args=(len(cs), room, b), daemon=True)
                    worker.start()
                    b.close()
                    cs.append(c)
                    ps.append(worker)
                    if room:
                        assert c.poll(80) and c.recv() == "ready"
                if not room:
                    for c in cs:
                        if not getattr(c, "seen", False):
                            assert c.poll(60) and c.recv() == "ready"
                            c.seen = True
                for mode in modes.split(","):
                    test(cs[:n], mode, p, int(K), int(reps), room, out)
    finally:
        if p:
            p.stdin.close()
            p.wait(timeout=15)
        for c in cs:
            try:
                c.send(None)
            except Exception:
                pass
        for w in ps:
            w.join(3)


if __name__ == "__main__":
    main()
