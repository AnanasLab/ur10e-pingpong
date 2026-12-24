"""Real camera transport only. No arm connection or controller program."""
import json
from pathlib import Path
import sys
import time
import numpy as np
from ball import LiveBall
from adapter import Q

root = Path(sys.argv[1])
camera = LiveBall(root, 181)
camera.armed = time.monotonic()
from stream import publish
publish(root/'armed.json', camera.armed)
for i in range(1250):
    target = camera.armed + .008*i
    time.sleep(max(0., target-time.monotonic()))
    camera(dict(q=Q), .008*i)
rows = [json.loads(s) for s in (root/'shadow.jsonl').read_text().splitlines() if s.endswith('}')]
rows = [r for r in rows if r['time']>camera.armed]
times = [r['time'] for r in rows]
print('Camera updates',len(rows),[sum(any(v[0]==j for v in r['items']) for r in rows) for j in range(3)])
print('Packet interval ms',np.percentile(np.diff(times)*1000,[50,95,99,100]))
print('Recognition', camera.ball.flight, camera.ball.reason)
