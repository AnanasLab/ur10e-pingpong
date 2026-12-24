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

def operator(args,answer,fail_at=None):
    hits=[]
    returns=[]
    def execute(connect,pos,source,dest,**kwargs):
        pkt=source({},.25)
        trial=next(j for j in range(1,6) if r.Replay(j).seq[0]['track']==pkt[1])
        hits.append(trial)
        if len(hits)==fail_at:raise TimeoutError('loss')
        source({},r.Replay(trial).seq[-1]['t']+.25)
        goal=r.Q+trial*.003
        return dict(stopped=True),dict(row,q=goal,last_goal=goal)
    def index(connect,pos,path,end):
        returns.append(path)
        return row
    with tempfile.TemporaryDirectory() as folder,contextlib.ExitStack() as stack:
        (Path(folder)/"trials.json").write_bytes((r.D/"trials.json").read_bytes())
        for obj,key,value in [(r.s,'still',lambda:row),(r.s,'exclusive',contextlib.nullcontext),
                (r.s,'opening',lambda:(181,row)),(r,'D',Path(folder)),(r,'execute',execute),
                (r,'index',index),(r.s,'connect',lambda *a: (_ for _ in ()).throw(AssertionError())),
                (r.sys.stdin,'isatty',lambda:True),(r.signal,'signal',lambda *a:None)]:
            stack.enter_context(patch.object(obj,key,value))
        stack.enter_context(patch('builtins.input',return_value=answer))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        try:r.main(args)
        except TimeoutError:assert fail_at
        logs=list(Path(folder).glob('*/series.jsonl'))
        if hits:
            assert len(logs)==1
            records=[json.loads(x) for x in logs[0].read_text().splitlines()]
            assert [e['trial'] for e in records]==hits
            assert len(returns)==sum(e['complete'] for e in records)
            assert records[-1]['complete']==(fail_at is None)
    return hits

assert operator(['4'],'GO 4')==[1,2,3,4]
assert operator(['4','--trial','2'],'GO 4')==[2]*4
assert operator(['1','--trial','4'],'GO')==[4]
assert operator(['4'],'GO')==[]
assert operator(['4'],'')==[]
assert operator(['4'],'GO 4',2)==[1,2]
assert operator(['4','--preview'],'GO 4')==[]
near=dict(row,q=r.Q+np.radians(.09))
assert r.preview(near,181,r.Q) is near
for bad in (dict(row,q=r.Q+.04),dict(row,running=True)):
    try:r.preview(bad,181,r.Q)
    except RuntimeError:pass
    else:raise AssertionError('unsafe restart')
print('CLI, selection, cancellation, interrupted series and pose tests passed')
