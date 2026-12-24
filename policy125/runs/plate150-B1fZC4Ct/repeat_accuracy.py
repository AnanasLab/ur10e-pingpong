"""One Winter swing followed by passive rebounds. Stop on miss or third impact."""
from winter150 import *
import sys,time
from multiprocessing import Pool
MODES=[('half',n) for n in (24,32,48,192)]+[('narrow',48)]
def run(i):
    rows=[]
    for mode,n in MODES:
        cfg=episode(i);b=Bench(cfg)
        held=b.grip()
        b.place_ball(cfg['delay']);b.ball.qvel[:]=cfg['velocity']+cfg['spin']
        cfg['delay']=0.
        b.schedule='half';b.substeps=n
        if mode=='narrow':b.gap_limit=.002
        b.nsteps=0
        start=time.perf_counter();z=[];blocked=False;hits=[];height=[]
        for k in range(330):
            t=.008*k
            b.goal=Q+.012*(1-np.cos(8*max(0.,min(np.pi/8,t-.09))))*np.array([0,-1.,0,1.,0,0])
            if i>=225:
                expr=1-np.cos(6*min(np.pi/6,t))
                b.goal=Q+expr*np.array([0.,-.047,-.019,.038,0,0])
            st=b.advance()
            blocked=blocked or bool(b.control.blocked)
            if len(b.impacts)>len(hits):
                if z:height.append(max(z)*1000)
                hits.append([(b.impacts[-1]-b.base)*1000,*((b.R.T@(st['ball'][:3]-st['x']))[:2]*1000)])
                z=[]
            if hits:z.append(st['ball'][2])
            if st['ball'][2]<st['x'][2]-.07 or len(hits)>=3:break
        row=dict(seed=i,hz=n*500,mode=mode,elapsed=time.perf_counter()-start,sim=b.d.time-b.base,blocked=blocked,held=held and b.supported(),sat=b.sat,steps=b.nsteps,hits=hits,heights=height)
        rows.append(row);b.close()
    return rows
if __name__=='__main__':
    with Pool(5) as pool,open('repeat_accuracy.jsonl','w') as f:
        for rows in pool.imap(run,range(201,201+int(sys.argv[1]))):print(json.dumps(rows,default=float),file=f,flush=True)
