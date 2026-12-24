"""Read-only, offline validation of the published scorecards and the replay subset."""
from collections import Counter
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def rows(filename):
    with (ROOT / "research" / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, what):
    if not ok:
        raise ValueError(what)


def main():
    live = ROOT / "plate-live-1221"
    for filename, expected in [
        (live / "actor.npz", "9ea4029a3c0afb6a3591f3b619228f706c9a0e2cf5f0d919c66f52f5e9fa043b"),
        (ROOT / "policy125/runs/plate150-B1fZC4Ct/plate150-streak-7404270/status2132gpu.npz", "9ea4029a3c0afb6a3591f3b619228f706c9a0e2cf5f0d919c66f52f5e9fa043b"),
        (ROOT / "policy125/runs/vision40-yiFinZ2p/export/vision.pt", "8b0626b88205d262de199ac13c2d695c6815c4437a6df9a18926a1f0ed0b9f66"),
    ]:
        check(hashlib.sha256(filename.read_bytes()).hexdigest() == expected, filename)
    print("Model hashes OK")
    logs = sorted((live / "logs").glob("real-*/rally.npz"))
    check(len(logs) >= 4, "Missing replays")
    for path in logs:
        for name, fields in [("rally.npz", ["steps", "points", "neutral"]), ("mount.npz", ["q", "x", "R"])]:
            with ZipFile(path.with_name(name)) as f:
                check(f.testzip() is None, path)
                check(all(k + ".npy" in f.namelist() for k in fields), (path, fields))
        size = path.with_name("detections.bin").stat().st_size
        check(size > 0 and size % (19 * 8) == 0, path)
    print(f"Replay containers OK ({len(logs)})")
    trials = rows("PingJoint78/trials.csv")
    for dataset, profile, expected in [
        ("native100", "stock", (0, 24)),
        ("native100", "raised", (11, 24)),
        ("native100", "mix_low", (24, 24)),
        ("field", "mix_low", (256, 256)),
        ("broad", "mix_low", (124, 128)),
        ("stress", "mix_low", (70, 128)),
    ]:
        group = [r for r in trials if r["dataset"] == dataset and r["profile"] == profile]
        check(len(set(x["trial"] for x in group)) == len(group), "Duplicate trial")
        score = sum(int(r["returns"]) >= 100 for r in group)
        check((score, len(group)) == expected, (dataset, profile, score, len(group)))
        print(f"{dataset} / {profile} : {score}/{len(group)}")
    runs = rows("Vision49/results.csv")
    hits = Counter(r["grip"] for r in rows("Vision49/impacts.csv") if r["run"] == "yolo" and int(r["hit"]))
    check(len(runs) == len({r["grip"] for r in runs}) == 49, "Vision49 grips")
    check(all(int(r["active"]) == hits[r["grip"]] for r in runs), "Vision49 mismatch")
    for key, expected in [("active", 48), ("ideal", 49)]:
        score = sum(int(r[key]) == 10 for r in runs)
        check(score == expected, key)
        print(f"Vision49 / {key} : {score}/49")


if __name__ == "__main__":
    main()
