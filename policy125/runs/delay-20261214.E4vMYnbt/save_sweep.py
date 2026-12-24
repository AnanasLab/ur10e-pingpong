"""Re-render the first random release and compare detector output and physical trajectory."""
from randomized import *
import os
idx=0
folder=Path('sweep/frames')
folder.mkdir(parents=True,exist_ok=True)
select('high')
with Task(False,width=.0285,d=25) as task:
    wrap(task);render_on(task,('wrist',))
    timer=SubstepDriver(task)
    camera,command,_,_=schedules(idx,'random')
    timer.begin(make_controller(),folder,camera,command,batch=True)
    r=timer.finish(trial(task,release(idx),timer,20,'rgb'))
    with np.load('sweep/random/0.npz') as d:
        for k in ('a','h','events','obs','consumed','issued','applied','exposures'):
            np.testing.assert_allclose(r[k],d[k],atol=1.e-9,rtol=0)
        assert str(d['stop'])==r['stop']
        print('Replay verified',r['stop'],len(r['events']),flush=True)
