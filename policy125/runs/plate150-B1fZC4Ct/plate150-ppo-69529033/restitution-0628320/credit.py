"""Private CPU control-path audit. Perturbations are applied in this process only."""
import test as t
import credit_roll
t.r=credit_roll
from pathlib import Path
import numpy as np,json
from multiprocessing import Pool
root=Path(__file__).parent
ctrl=t.w.ctrl
standard=ctrl.arm_approach
speed=ctrl.SPEED[:6]
acc=ctrl.ACC.copy()
class Observe(t.Bench):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pre=[]
    def advance(self):
        global check
        if not started or len(t.record)>=2:return super().advance()
        now=self.d.time-self.base
        x=self.control.x[:6].copy()
        v=self.control.v[:6].copy()
        qd=self.v.copy()
        p=self.R[:,2]@self.racket.qvel[:3]
        pos=self.R.T@(self.ball.qpos[:3]-self.racket.qpos[:3])
        omega=self.racket.qvel[3:].copy()
        check=True
        s=super().advance()
        check=False
        err=self.goal-x
        requested=ctrl.arm_approach(err)
        u=self.control.v[:6]
        gain=max(1.,np.max(np.abs(requested-v)/(ctrl.ACC[:6]*ctrl.DT)))
        demand=v+(requested-v)/gain
        self.pre.append((now,p,omega,pos,err,requested,qd,u.copy(),int(gain>1.00001),int(np.max(abs(demand-u))>1.e-7),self.goal.copy()))
        return s
    def close(self):
        global trace
        trace={}
        if self.pre:
            time,norm,omega,loc,err,requested,qd,u,sat,bound,goals=map(np.asarray,zip(*self.pre))
            c=t.record[1] if len(t.record)>1 else None
            # local speed at fixed contact point before the first active contact
            arm=loc[-1] if c else np.zeros(3)
            curve=norm+omega[:,0]*arm[1]-omega[:,1]*arm[0]
            trace=dict(maxerr=np.max(abs(err),axis=0).tolist(),maxgoal=np.max(abs(goals-neutral),axis=0).tolist(),maxrequest=np.max(abs(requested),axis=0).tolist(),maxref=np.max(abs(u),axis=0).tolist(),maxjoint=np.max(abs(qd),axis=0).tolist(),n=len(sat),sat=int(sum(sat)),bound=int(sum(bound)),center_peak=max(norm),peak=max(curve),caps=self.sat)
            if c:
                trace.update(v=c['p_vn'],vz=c['p_vz'],vout=c.get('vz_out'),tilt=float(np.rad2deg(np.arccos(c['n'][2]))),dt=c['time']-t.record[0]['time'])
        super().close()

class Audit(t.r.Player):
    def __init__(self,ref):
        global neutral
        neutral=ref.copy()
        super().__init__(ref)
    def update(self,obs):
        self.now=obs['t']
        return super().update(obs)
    def goal(self,raw):
        global started
        started=True
        if variant=='standard':
            tape.append(raw.copy())
        else:
            raw=tape[min(len(sent),len(tape)-1)].copy()
        if variant=='wrist':
            raw[3]=.070 if self.plan[3]-self.now>.245 and not any(a[3]<0 for a in sent) else -.25
        if variant.startswith('gain'):
            raw[3]*=float(variant[4:])
        sent.append(raw.copy())
        return super().goal(raw)
def approach(error):
    if not check:return standard(error)
    if variant=='direct':
        return error/max(ctrl.DT,np.max(abs(error)/speed))
    if variant=='curve9':
        # Taper within old absolute speed caps, changing only the taper gain.
        distance=max(abs(error))
        if not distance:return np.zeros(6)
        return error * min(1./ctrl.DT,ctrl.SPEED[0]/distance,(1.5*9*distance/np.sqrt(ctrl.SPEED[0]))**(2/3)/distance)
    return standard(error)
def run(seed):
    global tape,sent,started,check,variant
    tape=[]
    out={}
    for variant in ['standard','wrist','gain2','gain5','gain10']:
        sent=[];check=False;started=False
        row=t.run(('tiny','floor85',seed))
        out[variant]=dict(ret=row['ret'],first_score=row['first_score'],first_cost=row['first_cost'],charges=row['charges'],scores=row['scores'],seed=seed,heights=row['heights'],hits=row['hits'],blocked=row['blocked'],held=row['held'],**trace)
    return out
if __name__=='__main__':
    t.weights={'tiny':t.snapshot()};t.w.field=t.field
    t.r.Bench=Observe;t.r.Player=Audit;ctrl.arm_approach=approach
    with Pool(9) as pool,open(root/'credit.jsonl','w') as f:
        for x in pool.imap(run,range(80000,80040)):
            print(json.dumps(x),file=f,flush=True)

