"""Start with zero gap, without applying the regular 30 mm early stop to resting contacts."""
import numpy as np,csv,sys
from drive import jac,ctrl,inverse_approach,DT,P
from exact import Task,wrap,trial,make_controller,select,SubstepDriver,jitter,render_on,Path
from local_view import render_local
from scipy.optimize import linprog

def free_trace(task):
    state_fn=task.backend.advance
    task.liftoff=[]
    def record(n,frames):
        state=state_fn(n,frames)
        obj=state['objects'];T=obj['racket']['pose'];normal=T[:3,2]
        blade=T[:3,3]+T[:3,:3]@[0,-.129,.006]
        delta=obj['ball']['pose'][:3,3]-blade
        on=any({h['a'],h['b']}=={'ball','blade'} and h['normal_N']>0 for h in state['contacts'])
        task.liftoff.append([state['solver_time'],normal@delta-.020,np.linalg.norm(delta-normal*(normal@delta)),on,blade[2]-P[2]])
        return state
    task.backend.advance=record

class Pulse:
    # A short, repeatable stress test in simulation. No model or limits are changed.
    def __init__(self,a):
        self.a=a
    def reset(self):
        self.i=0
    def policy(self,o):
        t=self.i;self.i+=1
        ramp=max(0,min(t+1,16-t-1)) if t<16 else -max(0,min(t-15,31-t))
        return inverse_approach(o,self.a*(ramp*DT)),.0285

def test(task,driver,player,xy):
    task.touch.clear();task.liftoff.clear()
    driver.begin(player,None,jitter(70,0,1),jitter(70,0,2))
    o=task.reset([*xy,.020],np.zeros(6))
    blocked=0
    for _ in range(150):
        o=task.e.step(*driver.policy(o))
        blocked+=int(o['motion_blocked'])
    driver.active=False
    a=np.asarray(task.liftoff)
    # A roll off the edge never counts as a launch.
    out=np.flatnonzero(a[:,2]>.070)
    valid=a[:out[0]] if len(out) else a
    grounded=np.flatnonzero(valid[:,3]>0)
    free=np.diff(np.r_[-1,grounded,len(valid)])-1
    acceleration=np.diff(a[3::4,4],2)/DT**2
    return [len(a)*.002,valid[:,1].max()*1e3,free.max()*2,valid[:,2].max()*1e3,
            int(len(out)>0),-acceleration.min(),blocked],a

def main(tag,local,mat=25):
    select('high')
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    out=Path(tag);out.mkdir(exist_ok=True)
    with Task(False,width=.0285,d=mat) as task:
        wrap(task)
        if local:render_local(task)
        else:render_on(task,('wrist',))
        free_trace(task)
        task.reset([0,0,.020])
        J=jac(task.e.controller);limits=ctrl.ACC[:6]
        full=np.sum(abs(J[2])*limits)
        axis=-linprog(J[2],A_eq=J[[0,1,3,4,5]],b_eq=np.zeros(5),bounds=list(zip(-limits,limits))).fun
        print('at rest, unrestricted direction & vertical only',full,axis,flush=True)
        np.savetxt(out/'limits.txt',[full,axis])
        arm=limits*np.sign(J[2])
        drv=SubstepDriver(task)
        with (out/'lift.csv').open('w') as f:
            w=csv.writer(f)
            w.writerow(['mode','id','duration_s','peak_gap_mm','longest_free_ms','radial_max_mm','edge','peak_down_m_s2','blocked'])
            for mode in ['regular','pulse']:
                for j in range(1151,1176):
                    xy=np.zeros(2) if j==1151 else rows[j,4:6]
                    stats,a=test(task,drv,make_controller() if mode=='regular' else Pulse(arm),xy)
                    w.writerow([mode,'center' if j==1151 else j,*stats])
                    if j==1151:
                        print(mode,stats,flush=True)
                        np.save(out/(mode+'.npy'),a)
        with (out/'drop.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['height_mm','id','hits','stop','target','median_last5_cm'])
            for h in [20,40,60,80]:
                for j in range(1152,1176):
                    row=rows[j].copy();row[6]=.020+h*.001;row[7:13]=0
                    task.liftoff.clear()
                    drv.begin(make_controller(),None,jitter(70,0,1),jitter(70,0,2))
                    r=drv.finish(trial(task,row,drv,20,'rgb'))
                    last=r['h'][-5:]*100
                    goal=r['stop']=='goal' and np.all((25<=last)&(last<=35))
                    w.writerow([h,j,len(r['events']),r['stop'],int(goal),np.median(last) if len(last)==5 else ''])
                    np.savez_compressed(out/f'h{h}_{j}.npz',h=r['h'],events=r['events'],stop=r['stop'])
                f.flush();print('height',h,flush=True)
if __name__=='__main__':main(sys.argv[1],'--local' in sys.argv)
