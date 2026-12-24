from winter150 import *
import sys,time
from multiprocessing import Pool
MODES=[('half',n) for n in (16,24,32,40,48)]+[('narrow',n) for n in (16,24,32,40,48)]+[('fixed',192)]
def run(i):
    rows=[]
    for mode,n in MODES:
        cfg=episode(i);b=Bench(cfg)
        held=b.grip()
        b.place_ball(cfg['delay']);b.ball.qvel[:]=cfg['velocity']+cfg['spin']
        cfg['delay']=0.
        b.schedule='half' if mode=='narrow' else mode
        if mode=='narrow':b.gap_limit=.002
        b.substeps=n;b.track_collision=True
        b.nsteps=0
        start=time.perf_counter();z=[];blocked=False;speed=None
        for k in range(130):
            t=.008*k
            b.goal=Q+.012*(1-np.cos(8*max(0.,min(np.pi/8,t-.09))))*np.array([0,-1.,0,1.,0,0])
            if i>=225:
                # A faster commanded swing. Controller retains stock acceleration and speed.
                expr=1-np.cos(6*min(np.pi/6,t))
                b.goal=Q+expr*np.array([0.,-.047,-.019,.038,0,0])
            st=b.advance()
            blocked=blocked or bool(b.control.blocked)
            if b.impacts:
                if speed is None:speed=b.racket.qvel[2]
                z.append(st['ball'][2])
                if b.ball.qvel[2]<0 and len(z)>5:break
        row=dict(seed=i,hz=n*500,mode=mode,elapsed=time.perf_counter()-start,sim=b.d.time-b.base,blocked=blocked,held=held and b.supported(),sat=b.sat,steps=b.nsteps,speed=speed)
        if b.exit_contact is not None:
            v=b.exit_contact
            row.update(apex=max(z)*1000,hit=(b.trace[0][0]-b.base)*1000,cor=-v[1]/b.trace[0][1],e=b.trace[0][2],vel=v[2:5],spin=v[5:8])
        rows.append(row);b.close()
    return rows
if __name__=='__main__':
    with Pool(5) as pool,open('narrow.jsonl','w') as f:
        for rows in pool.imap(run,range(201,201+int(sys.argv[1]))):print(json.dumps(rows,default=float),file=f,flush=True)
