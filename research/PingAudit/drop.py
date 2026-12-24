"""Static face test in Sorbonne Lab with free racket held by jaws. SI."""
import csv,json
from rig import configure
from flights import Task, read, P, Q, wrap, np
from design import release
def test(n=64):
    configure()
    rows=[];stats=[]
    for k,d,mul in [(237500,25,1),(237500,65,1),(190000,25,1),(237500,25,2),(237500,25,4),(237500,25,8),(190000,25,4)]:
        with Task(False,width=.0285,k=k,d=d) as s:
            s.e.capture_enabled=False
            wrap(s)
            if mul!=1:
                # Static arm only. Repeat each prescribed pose and keep 8ms controller steps.
                s.backend.m.opt.timestep=.002/mul
                old=s.backend.advance
                def advance(n,frames):
                    v=None
                    for j in range(n):
                        f=None if frames is None else {k:a[j:j+1] for k,a in frames.items()}
                        for sub in range(mul):
                            v=old(1,f)
                    return v
                s.backend.advance=advance
            assert np.allclose(s.backend.m.pair_solref[-1],[-k,-d])
            for seed in range(100001,100001+n):
                r=release(seed)
                r[6]=np.random.default_rng([874,seed]).uniform(.30,.50)
                s.touch.clear()
                s.reset(r[4:7],r[7:])
                for j in range(50):
                    s.e.step(Q,.0285)
                    if s.touch and (j+1)*.008>s.touch[0][0]+.018: break
                assert len(s.touch)==1
                assert abs(s.backend.d.time-(j+1)*.008)<1.e-6
                xyz,v=read(s.e,'ball')
                face=s.face()[0]
                vz2=2*9.81*(xyz[2]-face[2]-.020)+v[2]**2
                assert v[2]>0
                e=np.sqrt(vz2/(r[9]**2+2*9.81*(r[6]-.020)))
                rows.append(dict(k=k,d=d,dt_ms=2/mul,seed=seed,z=r[6],rho=np.linalg.norm(s.touch[0][1:3]),
                    apparent_e=e,apex_above_contact=vz2/19.62,vx=v[0],vy=v[1]))
        data=rows[-n:]
        q=lambda key:np.round(np.percentile([r[key] for r in data],[5,50,95]),5).tolist()
        row=dict(k=k,d=d,dt_ms=2/mul,n=n,e_p5_50_95=q('apparent_e'),apex_p5_50_95=q('apex_above_contact'),
            outside=int(sum(not (.75<=r['apparent_e']<=.90) for r in data)))
        stats.append(row)
        print(row,flush=True)
    with open('drop.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader();w.writerows(rows)
    json.dump(stats,open('drop.json','w'),indent=2)
if __name__=='__main__':test()
