"""Closed loop using the stand planner, a fitted response and delivered synthetic bearings."""
import sys,json,time,numpy as np,torch
from pathlib import Path
from adapter import Q,Bridge,feedback,DT,blade
from model import poses
from tracker import RallyTrack
from ball import wrist,Ball
from rhythm import Rhythm
from functools import lru_cache
torch.set_num_threads(1)
fir=np.array(json.loads(Path('lab/drive.json').read_text())['weights'])
pos=181
start=feedback(Q,pos)
class Response:
    def __init__(self):
        self.buf=np.tile(start,(len(fir),1))
    def step(self,goal):
        self.buf[1:]=self.buf[:-1].copy();self.buf[0,:6]=goal
        return fir@self.buf
@lru_cache
def planner():
    return Bridge(calibrated=True)
@lru_cache
def policy(mode):
    return Rhythm(mode)
def run(seed,short=True,mode=None,profile='speed',*,fixed_e=None,stationary=False,ticks=480):
    rng=np.random.default_rng(seed)
    x=np.r_[rng.uniform(-.02,.02,2),rng.uniform(.34,.60)]
    v=np.r_[rng.uniform(-.06,.06,2),0.]
    spin=np.zeros(3)
    accel=lambda v:np.array([0.,0.,-9.81])-.1*np.linalg.norm(v)*v
    tr=RallyTrack(short=short)
    b=Ball()
    arm=planner(); arm.policy=policy(mode);arm.policy.incoming=None
    arm.reset(start)
    q=start.copy();dq=np.zeros(6)
    delay=Response()
    images=[]
    hits=[]
    peak=0.
    reason='time'
    # Clock jitter for the camera, fixed over a trial
    lag=.070+rng.uniform(-.008,.008); e_shift=rng.uniform(-.04,.04)
    nfull=0
    stop=None
    p,R,_=blade(poses(q)); n=-R[:,1]
    for i in range(ticks):
        t=i*DT
        packet=False
        if int(i*60*DT)>int((i-1)*60*DT) or i==0:
            cam=tr.tracker.cam
            T=cam.T[None,:,:3].clone()
            transform=wrist(q[:6],181)
            T[0,0]=torch.tensor(transform)
            uv,seen=cam.project(torch.tensor(x[None],dtype=torch.float32),T)
            pixels=uv[0].numpy()+cam.sigma.numpy()*rng.standard_normal((3,2))
            ok=seen[0].numpy() & (rng.random(3)>.025)
            items=[[j,t+lag,*pixels[j],.95,0.,bool(ok[j])] for j in range(3)]
            images.append((t+lag+.005,items,transform))
        if images and t>=images[0][0] and stop is None:
            _,items,T=images.pop(0)
            track=tr.update(items,t,T)
            packet=b.read(dict(time=t,track=track,flight=tr.flight),t,0.)
            if packet is None:stop=t
        if stop is not None:
            if t-stop>.16:
                reason='timeout';break
            packet='brake'
        if b.first is not None and not stationary:
            try:goal=arm.drive(q,dq,packet)
            except (RuntimeError,ValueError) as exc:
                reason=str(exc);break
            nxt=delay.step(goal)
        else:nxt=delay.step(Q)
        dq=(nxt[:6]-q[:6])/DT
        q=nxt
        endp,R,_=blade(poses(q));endn=-R[:,1]
        a=accel(v)
        end=x+DT*(v+.5*DT*a)
        d=(x-p)@n-.02;tail=(end-endp)@endn-.02
        peak=max(peak,x[2]-p[2]-.02)
        if d>0 and tail<=0:
            h=DT*d/(d-tail)
            point=x+h*(v+.5*h*a)
            off=point-(p+(endp-p)*(h/DT))-.02*endn
            if np.linalg.norm(off)>=.075:reason='miss';break
            rel=(endp-p)/DT-endn*((endn-n)@off/DT)
            incoming=v+h*a
            vn=(incoming-rel)@endn
            e=.729 if profile=='const' else np.clip(.97+.13*vn,.71,.89)+e_shift
            if fixed_e is not None:
                e=fixed_e
            impulse=max(0.,-(1+e)*vn)
            slip=incoming-rel-vn*endn-.020*np.cross(spin,endn)
            jt=-slip*min(.35*impulse/max(np.linalg.norm(slip),1.e-8),.4)
            out=incoming+endn*impulse+jt
            spin=spin-75*np.cross(endn,jt)
            if hits and t+h-hits[-1]['t']>=.2:nfull+=1
            hits.append(dict(t=t+h,up=rel[2],incoming=incoming[2],out=out[2],apex=peak,forecasts=tr.flight,rho=np.linalg.norm(off)))
            if len(hits)>1 and (hits[-1]['t']-hits[-2]['t']<.1 or len(hits)>=13):reason='end';break
            left=DT-h;a=accel(out)
            v=out+left*a;x=point+left*(out+.5*left*a)+.00001*endn;peak=0.
        else:x=end;v=v+DT*a
        p=endp;n=endn
        if x[2]<-.065:reason='lost';break
    return dict(seed=seed,nfull=nfull,hits=hits,reason=reason,flights=tr.flight,decisions=arm.calls)
modes=[(False,None),(True,None)]+[(True,(a,s,k)) for a,s,k in [(.115,1,5),(.115,0,5),(.135,0,5),(.1,0,5)]]
modes+=[(True,(a,s,k,g,h)) for a,s,k,g,h in [
    (0,0,0,1,2),(.115,0,10,1,2),(.115,1,18,1,2),(.115,.4,15,.8,1.5),
    (.130,.4,12,.6,.8),(.130,0,12,.7,1.4),(.12,0,12,1,1),(.13,.45,12,1.5,2)]]
def score(rows):
    from collections import Counter
    return [round(np.mean([r[k] for r in rows]),3) for k in ('nfull','flights')]+[round(np.mean([r['hits'][j]['up']*1e3 for r in rows if len(r['hits'])>j]),1) for j in (1,2,3)]+[dict(Counter(r['reason'] for r in rows))]
if __name__=='__main__':
    for i in map(int,sys.argv[3:]):
        rows=[run(k,*modes[i],profile=sys.argv[1]) for k in range(int(sys.argv[2]))]
        print(sys.argv[1],i,score(rows),flush=True)
        Path(f'bench-{sys.argv[1]}-{i}.json').write_text(json.dumps(rows))
