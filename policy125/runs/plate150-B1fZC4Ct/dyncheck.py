from winter150 import *
def one(i):
 c=episode(i);b=Bench(c,contact_hz=24000)
 ok=b.grip()
 if not ok:b.close();return dict(seed=i,grip=False)
 r=b.state()
 init=Rot.from_euler('xyz',c['deg'],degrees=True)
 tilt=lambda z:np.rad2deg(np.arccos(z[2,2].clip(-1,1)))
 hit=None;pre=None;out=None
 for k in range(int((c['delay']+.8)/.008)):
    v=b.ball.qvel[2]
    s=b.advance()
    if b.impacts and hit is None:hit=b.impacts[0]-b.base;pre=v
    if hit is not None and b.d.time-b.base>hit+.009:
        out=b.ball.qvel[2];break
 result=dict(seed=i,grip=True,stays=b.supported(),hold=c['delay'],hit=hit,pre=pre,post=out,requested=b.last_e,initial=tilt(init.as_matrix()),settled=tilt(r['R']),dx=(r['x']-FACE).tolist(),drift_mm=np.linalg.norm(r['x']-s['x'])*1000,final=tilt(s['R']),blocked=b.control.blocked)
 b.close();return result
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(5) as pool:
    with open('physics.jsonl','w') as f:
        for x in pool.imap(one,range(1,49)): print(json.dumps(x,default=float),file=f,flush=True)
