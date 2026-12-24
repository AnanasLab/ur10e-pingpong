"""Render 256 initial flights, 16 independent exposures per flight, with 8 resident workers."""

from drive_bench import free, msg, mp, sp, np, clock, json
from simworker import Scene, read, P, NAMES
import os


def worker(i, c):
    from native_size import configure_mode
    mode=os.environ['MODE']
    configure_mode(mode)
    s = Scene(i, "full")
    buffers = {k:v[0].size for k,v in s.env.scene.renderer.device.fbos.items()}
    if i == 0:
        print('FBO', mode, buffers, flush=True)
        open(mode+'.fbo.json','w').write(json.dumps(buffers))
    c.send(True)
    while True:
        seed = c.recv()
        if seed is None:
            break
        s.start("render")
        s.seq = seed
        s.reset()
        s.step_n = 0
        rng = np.random.default_rng(seed + 812)
        # Identical commands can be replayed without images. No label used by controller.
        for k in range(17):
            s.step(rng.normal(0, 0.20, 5), None)
            if k:
                xyz, v = read(s.env, "ball")
                c.send((s.tt * 0.008, xyz - P, v, np.stack([s.poses[j] for j in NAMES]), s.hits))
                assert c.recv() == k
    s.task.close()


def main():
    mode=os.environ["MODE"]
    os.environ["PING_LOFT"] = "1"
    print("idle", free(), flush=True)
    with open("crops.bin", "wb") as f:
        f.truncate(32 * 3 * 320 * 320 * 3)
    ctx = mp.get_context("forkserver")
    cs = []
    ps = []
    p = None
    try:
        p = sp.Popen(["bash", "gpu.sh", "learner.py"], stdin=sp.PIPE, stdout=sp.PIPE)
        assert p.stdout.readline().strip() == b"loaded"
        assert msg(p, "init 8 64 1") == "ready"
        for i in range(8):
            assert free()[0] > 3400
            c, b = ctx.Pipe()
            w = ctx.Process(target=worker, args=(i, b), daemon=True)
            w.start()
            b.close()
            ps.append(w)
            cs.append(c)
            assert c.poll(75) and c.recv()
        times = []
        records = []
        for g in range(-1, 32):
            begin = clock()
            seeds = [100001 + 8 * g + i for i in range(8)]
            for c, s in zip(cs, seeds):
                c.send(s)
            frames = []
            infer = 0
            for k in range(16):
                rows = [c.recv() for c in cs]
                t = clock()
                y = msg(p, "detect", length=72).reshape(8, 3, 3).copy()
                infer += clock() - t
                frames.append((rows, y))
                for c in cs:
                    c.send(k + 1)
            elapsed = clock() - begin
            if g >= 0:
                times.append([elapsed, infer])
                for i in range(8):
                    for k, (rows, y) in enumerate(frames):
                        records.append((seeds[i], k, *rows[i], y[i]))
            if g % 4 == 3 or g < 0:
                print(g, round(elapsed, 3), round(infer, 3), len(records), free(), flush=True)
        names = ["seed", "frame", "t", "xyz", "v", "T", "hit", "yolo"]
        data = {n: np.array(x) for n, x in zip(names, zip(*records))}
        assert len(data["seed"]) == 4096 and np.unique(data["seed"]).size == 256
        assert np.all(np.isfinite(data["xyz"]))
        np.savez_compressed(mode+".npz", **data)
        w, inf = np.array(times).sum(0)
        metrics = dict(
            triples=4096,
            total_sec=w,
            inference_sec=inf,
            total_no_inference_sec=w - inf,
            equivalent_2048_sec=np.array(times[:16]).sum(0)[0],
            triples_sec=4096 / w,
            boxes=(data["yolo"][:, :, 2] >= 0.25).sum(0).tolist(),
            intervals=times,
        )
        print(metrics, flush=True)
        open(mode+".json", "w").write(json.dumps(metrics, indent=2))
    finally:
        for c in cs:
            try:
                c.send(None)
            except Exception:
                pass
        for w in ps:
            w.join(3)
        if p:
            p.stdin.close()
            p.wait(timeout=15)


if __name__ == "__main__":
    main()
