from unittest.mock import patch
import numpy as np
import repeat as r
row=dict(q=r.END,v=np.zeros(6),running=False)
def simulate(stopped,end,complete,expected):
    def stroke(connect,pos,source,*args,**kwargs):
        if complete:
            for i in range(100):
                if source({},i*.008) is None:break
        return dict(stopped=stopped,decisions=8),end
    with patch.object(r,'execute',stroke),patch.object(r,'index') as index,patch.object(r.s,'still',side_effect=AssertionError):
        try:r.cycle(None,181,dict(q=r.Q),r.D/'mock',True)
        except RuntimeError:assert expected=='reject'
        else:assert expected!='reject'
        assert index.call_count==int(expected=='return')
simulate(True,row,True,'return')
simulate(True,row,False,'reject')
simulate(False,row,True,'reject')
simulate(True,dict(row,q=r.Q+.04),True,'reject')
simulate(True,dict(row,running=True),True,'reject')
near=dict(row,q=r.Q+np.radians(.09))
simulate(True,near,True,'skip')
assert r.preview(near,181) is near
assert r.dist(r.preview(row,181)['q'])<=r.START_TOL
print('cycle tests passed')
