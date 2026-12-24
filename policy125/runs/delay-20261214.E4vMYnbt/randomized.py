"""Paired evaluation on independent releases, with both persistent and packetwise delays."""
import csv,sys,json
from exact import (Task,wrap,render_on,select,SubstepDriver,make_controller,trial,
                   jitter,Path,np)
from design import schedules,release

def run(folder,kind,first,count):
    select('high')
    folder=Path(folder)/kind
    folder.mkdir(parents=True,exist_ok=True)
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,('wrist',))
        timer=SubstepDriver(task)
        for i in range(first,first+count):
            row=release(i)
            camera,command,base_cam,base_cmd=schedules(i,kind)
            # The policy has only the nominal 70 ms command estimate in both groups.
            timer.begin(make_controller(),None,camera,command,batch=True)
            r=timer.finish(trial(task,row,timer,20,'rgb'))
            path=folder/f'{i}.npz'
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**r,settings=[25,base_cam,base_cmd,70,25 if kind=='random' else 0,
                                                  8 if kind=='random' else 0],
                                trial_id=i,mode='new',local=False,rest=False,batch=True,initial=row,
                                condition=kind)
            tmp.replace(path)
            score=r['stop']=='goal' and np.all(abs(r['h'][-5:]-.30)<=.05)
            print(i,kind,round(base_cam,1),base_cmd,r['stop'],len(r['events']),int(score),flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
