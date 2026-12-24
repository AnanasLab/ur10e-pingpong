from unittest.mock import patch
import numpy as np
import repeat as r
row=dict(q=r.END,v=np.zeros(6),running=False)
for stopped,end,expected in [(True,row,1),(False,row,0),(True,dict(row,q=r.Q+.04),0),(True,dict(row,running=True),0)]:
    with patch.object(r,'execute',return_value=(dict(stopped=stopped,decisions=22),end)) as stroke,patch.object(r,'index') as index,patch.object(r.s,'still',side_effect=AssertionError):
        try:r.cycle(None,181,dict(q=r.Q),r.D/'mock',True)
        except RuntimeError:assert not expected
        assert stroke.call_args.kwargs['return_end']
        assert index.call_count==expected
print('cycle tests passed')
