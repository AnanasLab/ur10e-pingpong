"""Simulation only: Winter, native three views, delayed neural detections, 60Hz callbacks."""
import subprocess,sys,contextlib
from dataset import *
from align import estimate
from level import predict
from fusion import Tracker,DELAY,CAMS
from sorbonne.model import cameras
from sight import NAMES
class Detector:
    def __init__(self):
        self.proc=subprocess.Popen(['bash','rgb_sim','pipe150.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def __call__(self,ims):
        p=self.proc
        for crop in ims:p.stdin.write(crop.tobytes())
        p.stdin.flush()
        line=p.stdout.readline()
        if not line:raise RuntimeError('Detector process closed')
        return np.array(json.loads(line))
    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
def fk(q):
    return ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]])
class WinterPlate:
    def __init__(self,seed,sight,detector,*,contact_hz=24000):
        self.cam=sight
        self.detector=detector
        c=episode(seed)
        self.rng=np.random.default_rng(seed+2038)
        self.rgb=RGB(c,sight)
        self.b=b=Bench(c,contact_hz=contact_hz)
        self.tracker=Tracker()
        self.pending=[]; self.tick=0; self.frametime=.018
        self.batches=0

    def reset(self):
        b=self.b
        if not b.grip():raise RuntimeError('Lost grip during reset')
        imgs=self.rgb.at(0,lambda t:(b.racket.qpos[:3],b.R,FACE+[0,0,1.9],b.q))
        # Fusion changes the wrist extrinsic on every frame. This exposure is at the new grip.
        CAMS[0]['T']=cameras(fk(b.q))[NAMES[0]].tolist()
        pose=estimate([self.rgb.colour(im,j) for j,im in enumerate(imgs)])
        if pose is None:raise RuntimeError('No metal plate in images')
        b.goal=predict(*pose[:2])
        for i in range(160):b.advance()
        self.neutral=b.goal.copy()
        b.base=b.d.time
        b.place_ball(0.)
        self.seq=[b.state()]
        return self.observe()
    def state_at(self,t):
        i=int(max(0,t)/.008)
        i=min(i,len(self.seq)-2)
        a,b=self.seq[i:i+2];u=np.clip(t/.008-i,0,1)
        return tuple((1-u)*a[k]+u*b[k] for k in ('x','R','ball','q'))
    def pose_at(self,t):
        x,R,ball,q=self.state_at(t)
        return x,Rot.from_matrix(R).as_matrix(),ball[:3],q
    def observe(self):
        b=self.b
        t=b.d.time-b.base
        updates=[]
        while self.pending and self.pending[0][0]<=t:
            ready,stamp,miss,boxes,wrist=self.pending.pop(0)
            CAMS[0]['T']=wrist.tolist()
            ball=self.tracker.push(stamp,miss,boxes)
            updates.append(dict(available=ready,stamp=stamp,boxes=[None if miss[j] else boxes[j].copy() for j in range(3)],ball=ball))
        return dict(t=t,q=b.q.copy(),dq=b.v.copy(),neutral=self.neutral.copy(),updates=updates,descending=self.tracker.fall)
    def step(self,goal=None):
        b=self.b
        if goal is not None:
            b.queued.append((b.d.time-b.base+self.rng.choice(DELAY),np.array(goal).copy()))
        self.tick+=1
        while b.d.time-b.base+1e-8<self.tick/60:
            self.seq.append(b.advance())
            if b.d.time-b.base>=self.frametime+.028:
                crops,stamp,miss,ready=self.rgb.capture(self.frametime,self.pose_at)
                boxes=self.detector(crops)
                T=cameras(fk(self.pose_at(stamp[0])[-1]))[NAMES[0]]
                self.pending.append((ready,stamp,miss,boxes,T))
                self.pending.sort(key=lambda u:u[0])
                self.batches+=1;self.frametime+=1/60
        return self.observe()
    def close(self):self.b.close()

if __name__=='__main__':
    s=Sight();reader=Detector()
    try:
        for i in map(int,sys.argv[1:]):
            env=WinterPlate(i,s,reader,contact_hz=int(os.environ.get("CONTACT_HZ","24000")))
            try:
                obs=env.reset()
                cue=None;n=0;estimates=0
                tilt=float(np.degrees(np.arccos(env.b.R[2,2])))
                while obs['t']<11 and (not env.b.impacts or obs['t']<env.b.impacts[0]-env.b.base+.16):
                    obs=env.step(obs['neutral'])
                    n+=len(obs['updates']);estimates+=sum(u['ball'] is not None for u in obs['updates'])
                    if obs['descending'] and cue is None:cue=obs['t']
                b=env.b
                row=dict(seed=i,contact_hz=500*b.substeps,tilt=tilt,n=n,xyz=estimates,first=cue,release=b.cfg['delay'],impacts=[t-b.base for t in b.impacts],held=b.supported())
                print(json.dumps(row,default=float),flush=True)
            finally:env.close()
    finally:reader.close();s.close()

