from unittest.mock import patch
import numpy as np
import repeat as r
import settle
row=dict(q=r.END,v=np.zeros(6),running=False)
for failed in (True,False):
    with patch.object(r,'execute',return_value=dict(stopped=True,decisions=22)),patch.object(r,'index') as index,patch.object(settle,'settled',side_effect=TimeoutError if failed else None,return_value=row):
        try:r.cycle(None,181,dict(q=r.Q),r.D/'mock',True)
        except TimeoutError:assert failed
        assert index.call_count==int(not failed)
print('cycle tests passed')
