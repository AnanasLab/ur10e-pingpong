"""Check live IPC using only a temporary directory and controlled timestamps."""
import tempfile
from unittest.mock import patch
from stream import Live,publish
from adapter import *
from pathlib import Path
import json
p=Bridge()
try:
 for trial in range(1,6):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        p.reset(feedback(Q,175))
        reader=Live(root)
        seq=Replay(trial).seq
        base=1.
        i=0
        for j in range(150):
            ts=j*.008
            now=base+ts
            if i<len(seq) and seq[i]['t']+.15<=ts:
                publish(root/'packet.json',dict(time=base+.15+seq[i]['t'],track=seq[i]['track']))
                i+=1
            elif i==0:publish(root/'packet.json',dict(time=now-.001,track=None))
            elif i==len(seq) and ts>seq[-1]['t']+.17:publish(root/'packet.json',dict(time=now-.001,track=None))
            with patch('stream.time.monotonic',return_value=now):
                packet=reader(dict(q=p.controller.x[:6].copy()),ts)
            if packet is None:break
            p.drive(p.controller.x,p.controller.v[:6],packet)
        assert 12<=p.calls<=25 and j<149
        print('live source',trial,'calls',p.calls)
        with patch('stream.time.monotonic',return_value=now+.08):
            try:reader(dict(q=Q),ts+.08)
            except TimeoutError:pass
            else:raise AssertionError('stale source')
finally:p.close()
