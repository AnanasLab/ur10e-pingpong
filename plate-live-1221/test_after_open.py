from approach import *
from unittest.mock import patch
from backends.stand.servo import register
import tempfile
from pathlib import Path
def replay(self,connect,pos,watch,update):
    self.reset(self.initial)
    c=self.controller
    gaps=[]
    for _ in self.goals:
        gaps.append(self.g.inspect(c.x,.2))
        self.drive(c.x.copy(),c.v[:6].copy(),(),deadline=None,publish=lambda *args,**kw:True)
    np.testing.assert_allclose(c.x[:6],Q,atol=1.e-8)
    print('checked',len(gaps),'clearances mm',np.round(np.min(gaps,0)*1000,2))
q=np.load('offline/after_open.npy')
with closing(Servo()) as old:
    print('old',old.g.path(feedback(q,0),feedback(q,0)))
with patch.object(ApproachServo,'execute',replay), tempfile.TemporaryDirectory() as d:
    for w in [.06,.09,.12,.14]:
        approach(None,register(w),q,Path(d))
    approach(None,0,q,Path(d))
    approach(None,0,ctrl.HOME[:6],Path(d))
