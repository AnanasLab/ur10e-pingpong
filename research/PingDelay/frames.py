"""Re-render exact measured poses for detector tests. Only images go to detector."""
from exact import *
from task import ctrl
from sorbonne.model import cameras
from drive import P
import sys
def save(task):
    s=task.e.scene
    orig=s.capture
    def capture(links,objects):
        rgb=orig(links,objects)
        p=objects['ball']['pose'][:3,3]
        T=cameras(links)['wrist']
        poses.append((p-T[:3,3])@T[:3,:3])
        frames.append(wrist(rgb['wrist']))
        return rgb
    s.capture=capture
select('high');frames=[];poses=[]
with Task(False,width=.0285) as task:
    wrap(task);render_on(task,('wrist',));save(task);drv=SubstepDriver(task)
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    for i in [0,1,2]:
        drv.begin(make_controller(),None,jitter(70,0,i),jitter(70,0,i))
        r=drv.finish(trial(task,rows[i],drv,5,'rgb'))
        print(i,r['seen'],r['accepted'],flush=True)
np.savez_compressed('focal.npz',rgb=np.array(frames)[:,:,:,:][:,:,100:326],p=np.array(poses))
