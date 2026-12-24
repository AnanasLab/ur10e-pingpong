"""Simulation-only counterfactuals on the ten failed trials. Never used for evaluation scores."""
import numpy as np,sys
from pathlib import Path
from randomized import Task,wrap,render_on,select,SubstepDriver,make_controller,trial,jitter,release,schedules
from drive import P
FAIL=[1,3,6,7,17,26,29,33,36,37]
def rerun(kind,ids):
    select('high')
    path=Path('diagnosis')/kind;path.mkdir(parents=True,exist_ok=True)
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,('wrist',))
        times={}
        record=task.backend.advance
        def note(n,frames):
            s=record(n,frames)
            times[round(1000*s['solver_time'])]=s['objects']['ball']['pose'][:3,3].copy()-P
            return s
        if kind=='ideal_y':task.backend.advance=note
        timer=SubstepDriver(task)
        for i in ids:
            times.clear()
            camera,command,cc,cu=schedules(i,'random')
            if kind=='camera_only':command=jitter(70,0,0)
            if kind=='command_only':camera=jitter(70,0,0)
            player=make_controller()
            if kind=='ideal_y':
                # Oracle control: keep vision dropouts, exposure times and observed X/Z,
                # replace only the accepted noisy depth-axis coordinate at that same time.
                original=player.take
                def corrected(t,x,now):
                    if np.isfinite(x).all() and np.linalg.norm(x[:2])<=.14 and -.04<=x[2]<=.217:
                        x=x.copy();x[1]=times[round(1000*t)][1]
                    original(t,x,now)
                player.take=corrected
            timer.begin(player,None,camera,command,batch=True)
            r=timer.finish(trial(task,release(i),timer,20,'rgb'))
            np.savez_compressed(path/f'{i}.npz',**r,trial_id=i,condition=kind)
            score=r['stop']=='goal' and np.all(abs(r['h'][-5:]-.30)<=.05)
            print(i,kind,r['stop'],len(r['events']),int(score),flush=True)
if __name__=='__main__':rerun(sys.argv[1],FAIL)
