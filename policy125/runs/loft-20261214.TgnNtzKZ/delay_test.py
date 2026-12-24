"""Extra FIFO on the wrist-assisted policy in the original material."""
from bench import *
from wristlift import Loft
from sensor import render_on
select('high')
rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
with Task(False,width=.0285) as task:
    wrap(task);render_on(task,('wrist',))
    root=Path('lag80');root.mkdir(exist_ok=True)
    for j in range(1152,1176):
        r=trial(task,rows[j],Loft(),20,'rgb',delay=10)
        np.savez_compressed(root/f'{j}.npz',**r)
        print(j,r['stop'],len(r['events']),np.round(r['h']*100).astype(int),flush=True)
