"""Matched control with the previous monocular estimator."""
from exact import Task,wrap,render_on,trial,SubstepDriver,np,Path
from timed import Anticipate
from design import release,schedules
from rig import configure
import sys
def run(first,count):
    root=Path('mono');root.mkdir(exist_ok=True)
    configure()
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,('wrist',))
        timer=SubstepDriver(task)
        for i in range(first,first+count):
            c,u,cc,cu=schedules(i,'random')
            timer.begin(Anticipate(8,.006),None,c,u,batch=True)
            r=timer.finish(trial(task,release(i),timer,20,'rgb'))
            np.savez_compressed(root/f'{i}.npz',**r,trial_id=i,initial=release(i),settings=[25,cc,cu,70,25,8],mode='new',local=False,rest=False,batch=True,condition='random')
            print(i,r['stop'],len(r['events']),int(len(r['h'])==19 and np.all(abs(r['h'][-5:]-.30)<=.05)),r['accepted'],np.sum(r['a'][:,28]),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
