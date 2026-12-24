"""Longer closed-loop A/B. Stock cameras in both arms. Same RGB detector and command queue."""
from fixed import Fixed,action,closed,read,P
import numpy as np, sys, os

def collect(i,c,rep):
    mode=['stock','random'][i%2]
    closed.configure_mode("low")
    s=Fixed(i,"full")
    s.variant='ref'
    with np.load('kin-projection-48.npz') as f: m=dict(f)
    c.send('ready')
    for k in range(rep):
        seed=200001+i//2+4*k
        model=s.task.backend.m
        gen=np.random.default_rng([seed,9821])
        damping=gen.uniform(25.,65.)
        mu=gen.uniform(.20,.55)
        varied=mode=='random'
        assert np.isclose(model.pair_solref[-1,0],-237500)
        model.pair_solref[-1,1]=-damping if varied else -25.
        model.pair_friction[-1,:2]=mu if varied else .45
        s.start("rgb")
        s.seq=seed
        s.reset()
        s.jitter=np.random.default_rng([seed,8989])
        s.bias=s.jitter.normal(0,.45,(3,2))
        s.t0=s.jitter.normal(0,.0015,3)
        x=s.features()
        start_z=float(read(s.env,'ball')[0][2]-P[2])
        first=None
        for j in range(625):
            if first is None and not s.task.touch and x[14]>0: first=s.tt
            a=action(m,x,s)
            x,_,done=s.step(a,c)
            if done or len(s.task.touch)>=11: break
        h=s.previous if done else [float(h[0]) for h in s.task.touch]
        q=s.oldqueue if done else s.queue
        # Queue timestamp at the start of the first of two low-level ticks.
        start=first*.008 if first is not None else None
        arrived=False
        if first is not None and h:
            # Was any packet computed with fresh tracking scheduled in time?
            # This is not yet a measure of how much the face moved.
            arrived=any(np.ceil(a/8)*.008<h[0] for _,a in q.history[first:first+2])
        dt=np.diff(h)
        row=dict(mode=mode,damping=float(-model.pair_solref[-1,1]),friction=float(model.pair_friction[-1,0]),seed=seed,z0=start_z,first_s=start,cmd_nominal_ms=closed.schedules(seed,'random')[3],
            lead70=int(bool(h) and first is not None and start+.070<=h[0]),on_time=int(arrived),hits=len(h),
            flights=int(sum(dt>=.20)),loss_short=int(bool(len(dt)) and dt[-1]<.20),blocked=s.blocks,
            timed_out=int(j==624 and len(h)<11),ticks=j+1,times_s=h)
        c.send(row)
    c.send('done')
    s.task.close()

if __name__=='__main__' and sys.argv[1]=='rgb':
    closed.collect=collect
    closed.open=lambda name,*a,**kw: open('long.jsonl' if name=='closed.jsonl' else name,*a,**kw)
    closed.main(8)
