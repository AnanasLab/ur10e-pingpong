from sensor import *
from pixels import detect
import sys
def collect(task,rows):
    data=[]
    start=time.monotonic()
    for i in rows:
        xyz=trials[i,4:7];vel=trials[i,7:13]
        obs=task.reset(xyz,vel);task.touch.clear()
        last=0;frames=[]
        e=task.e
        for j in range(58):
            if obs['image'] is not None:
                stamp,q,images=e.latest
                assert np.array_equal(q,obs['q_image'])
                if stamp>last:
                    last=stamp;frames.append(np.r_[stamp,j,detect(obs['image']),detect(images['left'],'left')])
            obs=e.step(issue(e.controller,obs,j+1,1.45),task.width)
        assert len(task.touch)>=2
        data.append((i,np.array(frames),np.array(task.touch[:2])))
        if len(data)%32==1:
            print('RGB',i,len(data),round(time.monotonic()-start,2),np.isfinite(np.array([x[1] for x in data])[:,:,[2,6]]).mean((0,1)),flush=True)
    idx,raw,ev=map(np.array,zip(*data));np.savez_compressed('raw_rgb.npz',idx=idx,raw=raw,ev=ev)
if __name__=='__main__':
    trials=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    with Task(False,width=.0285) as task:
        wrap(task);render_on(task);collect(task,np.r_[0:48,1152:1152+int(sys.argv[1])])
