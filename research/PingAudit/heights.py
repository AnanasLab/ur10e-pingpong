"""Independent native Sorbonne Lab holdout with simulated pixels, no images, 10 return flights."""
import os,sys,json
import numpy as np
from fixed import Fixed, action
import simworker
from simworker import read, P, tool

class Eval(Fixed):
    def observe(self,t):
        if self.variant=='ref_stock':return self.normal(t)
        return super().observe(t)

def run(part,n):
    os.environ['PING_LOFT']='1'
    orig=simworker.np.memmap
    simworker.np.memmap=lambda *a,**kw: np.zeros((1,3,320,320,3),dtype='uint8')
    try: s=Eval(0,"")
    finally:simworker.np.memmap=orig
    with np.load('kin-projection-48.npz') as f: m=dict(f)
    rows=[]
    model=s.task.backend.m
    assert np.allclose(model.pair_solref[-1],[-237500,-25])
    for seed in range(200001+part,200001+n,4):
        gen=np.random.default_rng([seed,9821])
        damping=gen.uniform(25.,65.)
        mu=gen.uniform(.20,.55)
        for variant in ['ref','ref_random']:
            s.variant=variant
            varied=variant=='ref_random'
            model.pair_solref[-1,1]=-damping if varied else -25.
            model.pair_friction[-1,:2]=mu if varied else .45
            s.start("proxy")
            s.seq=seed
            s.reset()
            s.jitter=np.random.default_rng([seed,8989])
            s.bias=s.jitter.normal(0,.45,(3,2))
            s.t0=s.jitter.normal(0,.0015,3)
            x=s.features()
            xymax=0.; zmax=-1; peaks=[]
            for j in range(625):
                cmd=np.zeros(5) if variant=='ref_zero' else action(m,x,s)
                x,_,done=s.step(cmd,None)
                if done or len(s.task.touch)>=11: break
                if s.task.touch:
                    while len(peaks)<len(s.task.touch):peaks.append(0.)
                    peaks[-1]=max(peaks[-1],float(read(s.env,'ball')[0][2]-s.task.face()[0][2]-.020))
                xymax=max(xymax,np.linalg.norm((tool(s.env.controller)-P)[:2]))
                if s.task.touch:zmax=max(zmax,float(read(s.env,'ball')[0][2]-P[2]))
            h=s.previous if done else [float(h[0]) for h in s.task.touch]
            rows.append(dict(seed=seed,variant=variant,flights=int(sum(np.diff(h)>=.2)),times=h,
                apexes=peaks[:int(sum(np.diff(h)>=.2))],blocks=s.blocks,damping=-float(model.pair_solref[-1,1]),friction=float(model.pair_friction[-1,0]),
                max_excursion=float(xymax),peak=zmax,timeout=int(j==624)))
        if len(rows)%24==0:print(part,len(rows),flush=True)
    s.ref.close()
    s.task.close()
    json.dump(rows,open('heights'+str(part)+'.json','w'))
if __name__=='__main__':run(*map(int,sys.argv[1:]))
