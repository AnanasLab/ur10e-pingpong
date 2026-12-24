from winter150 import *
import time,csv,sys
from multiprocessing import Pool
# Same incoming trial, including friction, grip and nuisance motion.
MODES=[("fixed",1),("fixed",4),("fixed",16),("adaptive",48),("half",24),("half",48),("half",96),("fixed",96),("fixed",48)]
def sweep(i):
 c=episode(i);b=Bench(c)
 ok=b.grip()
 if not ok: raise RuntimeError(i)
 b.place_ball(c["delay"])
 b.ball.qvel[:]=c['velocity']+c['spin']
 # Start all comparisons with exactly the same state and integrator history.
 import copy
 template=b.d
 rows=[]
 steps=int((np.sqrt(2*c['height']/9.81)+.060)/.008)+1
 for schedule,n in MODES:
    b.d=copy.copy(template);b.q=b.d.qpos[:6];b.v=b.d.qvel[:6];b.ball=b.d.joint('free_ball');b.racket=b.d.joint('free_racket')
    b.sat=0;b.buf[:]=Q;b.schedule=schedule;b.substeps=n;b.last=-100.;b.impacts=[];b.nsteps=0;b.trace=[];b.exit_contact=None;b.track_collision=True
    t=time.perf_counter()
    for _ in range(steps):b.step(Q)
    elapsed=time.perf_counter()-t
    z=dict(seed=i,mode=schedule,hz=500*n,elapsed=elapsed,steps=b.nsteps,sim=steps*.008,contacts=len(b.trace),ok=int(bool(b.exit_contact)),sat=b.sat)
    if b.exit_contact:
        t0,vin,e,*_=b.trace[0]
        te,vo,*_=b.exit_contact
        z.update(e=e,cor=-vo/vin,penetration=max(r[-1] for r in b.trace)*1000,hit=(t0-template.time)*1000,contact_ms=1000*(te-t0),
          vx=b.ball.qvel[0],vy=b.ball.qvel[1],vz=b.ball.qvel[2],spin_x=b.ball.qvel[3],spin_y=b.ball.qvel[4],spin_z=b.ball.qvel[5],z=b.ball.qpos[2],flying=int(b.ball.qvel[2]>0))
    if b.exit_contact:
        # Exact continuation for vertical quadratic drag only (same proxy for all rates).
        velocity=b.ball.qvel[2]
        z['apex']=b.ball.qpos[2]+np.log1p(c['drag']*velocity**2/9.81)/(2*c['drag'])
    rows.append(z)
 b.close()
 return rows
if __name__=='__main__':
 with Pool(6) as pool,open('validation.jsonl','w') as f:
    for rows in pool.imap(sweep,range(101,int(sys.argv[1])+101)):
        print(json.dumps(rows,default=float),file=f,flush=True)
