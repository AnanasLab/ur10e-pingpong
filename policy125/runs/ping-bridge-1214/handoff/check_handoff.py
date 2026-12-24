import numpy as np
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import json, repeat as r
from jog.executor import Link
import execute
class LinkStub:
    def __init__(self,change):
        self.n=0
        self.change=change
    def sample(self):
        self.n+=1
        row=dict(q=r.Q,v=np.zeros(6),running=False,t=.002*self.n)
        if self.n==32:row.update(self.change)
        return row
def gate(row):r.check_handoff(row,r.Q)
stub=LinkStub(dict(v=np.full(6,.00111577)))
Link._idle(stub,50,gate)
assert stub.n==82
for change in (dict(running=True),dict(t=.50),dict(q=r.Q+.01)):
    try:Link._idle(LinkStub(change),50,gate)
    except (RuntimeError,TimeoutError):pass
    else:raise AssertionError(change)
try:Link._idle(LinkStub(dict(v=np.full(6,.00111577))),50)
except RuntimeError:pass
else:raise AssertionError('changed default')
with TemporaryDirectory() as directory,patch.object(execute,'session',side_effect=RuntimeError("busy")):
    log=Path(directory)/'err.json'
    try:execute.execute(None,181,None,log)
    except RuntimeError:pass
    assert json.loads(log.read_text())['summary']['decisions']==0
print('Idle gate and failed launch accounting verified')
