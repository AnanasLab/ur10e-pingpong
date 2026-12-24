"""Paired RGB check of the wrist-assisted strategy at both contact settings."""
from contact_check import *
from wristlift import Loft as Lift
from sensor import render_on
def test(d):
    select('high');rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    root=Path(f'lift{d}');root.mkdir(exist_ok=True)
    with Task(False,width=.0285,d=d) as task:
        wrap(task);render_on(task,('wrist',))
        for j in range(1152,1176):
            p=Lift()
            r=trial(task,rows[j],p,20,'rgb')
            np.savez_compressed(root/f'{j}.npz',**r)
            print(d,j,r['stop'],len(r['events']),np.round(r['h']*100).astype(int),r['accepted'],r['seen'],flush=True)
if __name__=='__main__':test(int(sys.argv[1]))
