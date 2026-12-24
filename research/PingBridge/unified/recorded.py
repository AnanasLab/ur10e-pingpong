"""Re-fit the offline detections. No hardware access."""
import sys
import json
from pathlib import Path
import torch
from tracker import RallyTrack
from ball import Ball
torch.set_num_threads(1)
base = Path(__file__).resolve().parents[2]/'PingShadow'
rows = [json.loads(line) for line in (base/'shadow.jsonl').read_text().splitlines()]
out = []
for m in json.loads((base/'metrics.json').read_text()):
    start = m['first']['time'] - .6
    tracker = RallyTrack()
    seq = []
    check = Ball()
    for r in rows:
        if not start <= r['t'] < start+3.5:continue
        tr = tracker.update(r['items'],r['t'])
        d = dict(time=r['t']-start,track=tr,flight=tracker.flight)
        check.read(d, d['time'],0.)
        seq.append(d)
    print(len(seq),check.flight, check.reason)
    out.append(seq)
Path(__file__).with_name('optical_trials.json').write_text(json.dumps(out,allow_nan=False))
