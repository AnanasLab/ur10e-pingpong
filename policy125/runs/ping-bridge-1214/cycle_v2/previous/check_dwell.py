from contextlib import nullcontext
from unittest.mock import patch
from time import monotonic
import json,sys
import numpy as np
from pathlib import Path
import settle
from repeat import inspect,preview
import stand
if sys.argv[1:]==['--read-only']:
    with stand.exclusive():
        row=settle.settled(stand.stopped)
        inspect(row)
        preview(row,181)
    print('read-only pose OK')
    sys.exit()
log=json.loads(Path(__file__).with_name('repeat-64ef57b0f2764270b0829ea625063550.json').read_text())
tail=[x[2] for x in log['rtde'][-25:]]
class Stream:
    def __init__(self,seq,change):
        self.i=0
        self.seq=iter(seq)
        self.change=change
    def read(self):
        self.i+=1
        row=dict(controller_s=self.i*.002,received_s=monotonic(),mode=7,q=np.zeros(6),v=np.full(6,next(self.seq)),offset=settle.OFFSET,running=False,safety_bits=1,normal=True)
        if self.i==50:row.update(self.change)
        return row
def test(seq,change={},timeout=2):
    f=Stream(seq,change)
    with patch.object(settle,'rtde',return_value=nullcontext(f)):
        settle.settled(lambda:False,timeout)
    return f.i
assert test(tail+[0]*100)==125
assert test([0]*99+[.00111577]+[0]*100)==200
assert test([.00111577]*10+[0]*100)==110
for change in [dict(running=True),dict(normal=False),dict(safety_bits=2),dict(received_s=0),dict(v=np.full(6,np.nan)),dict(offset=np.ones(6)),dict(controller_s=0)]:
    try:test([0]*100,change)
    except RuntimeError:continue
    raise AssertionError(change)
try:test([.00111577]*10000,timeout=.01)
except TimeoutError:pass
else:raise AssertionError
print('settle tests passed')
