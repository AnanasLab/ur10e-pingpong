"""Operator CLI regressions. No controller connection or jaw reads."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import repeat as r

row = dict(q=r.Q.copy(),v=np.zeros(6),running=False)
assert list(r.parse(['4'])[0]) == [1,2,3,4]
assert list(r.parse(['7'])[0]) == [1,2,3,4,5,1,2]
assert list(r.parse(['4','--trial','2'])[0]) == [2]*4
for args in (['0'],['-1'],['4','--trial','0'],['1','--trial','6']):
    with contextlib.redirect_stderr(io.StringIO()):
        try:r.parse(args)
        except SystemExit as e:assert e.code==2
        else:raise AssertionError(args)

def operator(args,answer):
    with tempfile.TemporaryDirectory() as folder,contextlib.ExitStack() as stack:
        (Path(folder)/"trials.json").write_bytes((r.D/"trials.json").read_bytes())
        for obj,key,value in [(r.s,'still',lambda:row),(r.s,'exclusive',contextlib.nullcontext),
                (r.s,'opening',lambda:(181,row)),(r,'D',Path(folder)),
                (r.s,'connect',lambda *a: (_ for _ in ()).throw(AssertionError())),
                (r.sys.stdin,'isatty',lambda:True),(r.signal,'signal',lambda *a:None)]:
            stack.enter_context(patch.object(obj,key,value))
        stack.enter_context(patch('builtins.input',return_value=answer))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        run=stack.enter_context(patch.object(r,'run_series'))
        r.main(args)
        return list(run.call_args.args[3]) if run.called else []

assert operator(['4'],'GO 4')==[1,2,3,4]
assert operator(['4','--trial','2'],'GO 4')==[2]*4
assert operator(['1','--trial','4'],'GO')==[4]
assert operator(['4'],'GO')==[]
assert operator(['4'],'')==[]
assert operator(['4','--preview'],'GO 4')==[]

def failed_start(*args):
    raise RuntimeError('busy')

with tempfile.TemporaryDirectory() as folder, patch.object(r,'run_controller',side_effect=failed_start) as run:
    d = Path(folder)/'run'
    try:
        r.run_series(None,181,row,r.parse(['4'])[0],d,False)
    except RuntimeError as exc:
        assert str(exc)=='busy'
    else:
        raise AssertionError('start unexpectedly succeeded')
    assert run.call_count == 1
    state=json.loads((d/'session.json').read_text())
    assert not state['stopped'] and state['steps']==state['completed']==0
    assert (d/'series.jsonl').read_text() == ''

near=dict(row,q=r.Q+np.radians(.09))
assert r.preview(near,181,r.Q) is near
for bad in (dict(row,q=r.Q+.04),dict(row,running=True)):
    try:r.preview(bad,181,r.Q)
    except RuntimeError:pass
    else:raise AssertionError('unsafe restart')
print('CLI, selection, cancellation, interrupted series and pose tests passed')

from ball import Ball
from play import prepare
b=Ball()
assert b.read(dict(time=.01,track=None),.02,0.) is False
assert b.read(dict(time=.01,track=None),.2,0.) is None
assert b.read(dict(time=.3,track=None),.3,0.) is None
with tempfile.TemporaryDirectory() as folder:
    d=Path(folder)/'vision.a'
    d.mkdir()
    q=r.Q+.039
    f=d/'motion.json'
    for hw,stopped in [(False,True),(True,False),(True,True)]:
        f.write_text(json.dumps(dict(summary=dict(hardware=hw,stopped=stopped,end_q=q.tolist(),pos=181))))
        try:prepare(d,181,q)
        except RuntimeError:assert not hw or not stopped
        else:assert hw and stopped
print('Stale observations and logged restart checks passed')
