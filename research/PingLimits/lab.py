"""Held-out simulation only. Nominal jaws and fixed camera mounts from Sorbonne Lab."""
import os, sys, json, argparse
import numpy as np
from drive import ctrl,jac,inverse_approach,tool,P,read
from closed import Trial,main,configure_mode
from early import startup,Noise
import stroke as st

def goal(c,target):
    J=jac(c)
    v=J@c.v[:6]
    linear=v[:3]+np.clip(target[:3]-v[:3],[-.0068,-.0068,-.008*st.RISE],[.0068,.0068,.008*st.RISE])
    tilt=-c.frames['tool0'][:2,1]-target[3:]
    acc=np.clip(121*tilt[::-1]*[1,-1]-16*v[3:5],-1.8,1.8)
    cmd=np.linalg.solve(J,np.r_[linear,v[3:5]+.008*acc,0.])
    return inverse_approach(dict(q=c.x[:6]),cmd)

def pose(c):
    return tool(c)-P,st.basis(c.frames['tool0'][None,:3,:3]),(jac(c)@c.v[:6])[:3]

class Night(Trial):
    def __init__(self,i,room):
        super().__init__(i,room)
        self.ref=ctrl.Controller()

    def reset(self):
        self.old=(list(getattr(self,'heights',[])),[float(q[0]) for q in self.task.touch])
        self.heights=[]
        super().reset()
        self.ref.reset()
        self.ref.x=self.env.controller.x.copy()
        self.ref.frames=ctrl.poses(self.ref.x)
        self.plan=np.array([[.277,2.67]])
        self.track=np.zeros((1,11))
        self.inc=np.zeros(6)

    def score_step(self,prev):
        if len(self.task.touch)>prev:
            self.heights.append(0.)
        if self.heights:
            z=read(self.env,'ball')[0][2]-self.task.face()[0][2]-.020
            self.heights[-1]=max(self.heights[-1],float(z))

    def features(self):
        t=.008*self.tt
        g=(self.tracker.forecast(t) if self.task.touch else
            startup(self.tracker._frames.values(),t,self.tracker.calib,Noise(np.hypot(.45,.20),.0015,.0005,.25)))
        self.track.fill(0.)
        if g is not None:
            self.track[0]=np.r_[g['position'],g['velocity'],g['return_xy'],g['return_time']-t,g['age'],1.]
            self.plan=st.timing(self.plan,True,self.track[:,5:6],self.track[:,8:9],t)
            self.forecasts+=1
        p,B,v=pose(self.env.controller)
        ref,_,rv=pose(self.ref)
        features=st.observation(p[None],B,v[None],ref[None],rv[None],self.track,self.plan,t,self.inc[None])[0]
        assert features.shape==(st.WIDTH,) and np.isfinite(features).all()
        return features.astype('f')

    def plan_target(self,inc):
        p,B,_=pose(self.env.controller)
        target=st.command(p[None],B,(tool(self.ref)-P)[None],self.track,self.plan,self.tt*.008,inc[None])[0]
        cmd=goal(self.ref,target)
        self.ref.step(ctrl.target(cmd,.0285))
        return cmd

from inference import infer

def one(s,seed,kind,label,m,c):
    gen=np.random.default_rng([seed,9821])
    damping=gen.uniform(25.,65.)
    mu=gen.uniform(.20,.55)
    model=s.task.backend.m
    assert np.isclose(model.pair_solref[-1,0],-237500)
    model.pair_solref[-1,1]=-damping if kind=='random' else (-65. if kind=='d65' else -25.)
    model.pair_friction[-1,:2]=mu if kind=='random' else .45
    s.start('rgb' if c else 'proxy')
    s.seq=seed
    s.reset()
    s.jitter=np.random.default_rng([seed,8989])
    s.bias=s.jitter.normal(0,.45,(3,2))
    s.t0=s.jitter.normal(0,.0015,3)
    x=s.features()
    z=float(read(s.env,'ball')[0][2]-P[2])
    history=np.zeros((max(st.LAGS)+1,st.WIDTH),dtype=np.float32)
    maxxy=0.
    for j in range(625):
        history[1:]=history[:-1].copy()
        history[0]=x
        x,_,done=s.step(infer(m,history),c)
        if done or len(s.task.touch)>=11:break
        maxxy=max(maxxy,float(np.linalg.norm((tool(s.env.controller)-P)[:2])))
    heights,times=s.old if done else (s.heights,[float(q[0]) for q in s.task.touch])
    n=int(sum(np.diff(times)>=.20))
    assert n<=len(heights) and len(times)==len(heights)
    return dict(seed=seed,kind=kind,label=label,z=z,flights=n,apexes=heights[:n],times=times,
        damping=-float(model.pair_solref[-1,1]),mu=float(model.pair_friction[-1,0]),
        maxxy=maxxy,blocked=s.blocks,timeout=int(j==624 and n<10),forecasts=s.forecasts)

def collect(i,c,rep):
    configure_mode('low')
    s=Night(i,'full')
    label=os.environ['POLICY']
    m=None if label=='base' else dict(np.load(label+'.npz'))
    c.send('ready')
    for k in range(rep):
        seed=int(os.environ['START'])+i//2+4*k
        c.send(one(s,seed,['stock','random'][i%2],label,m,c))
    c.send('done')
    s.ref.close()
    s.task.close()

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['proxy','rgb'])
    a.add_argument('--part',type=int,default=0)
    a.add_argument('--parts',type=int,default=1)
    a.add_argument('--start',type=int,default=200001)
    a.add_argument('--count',type=int,default=64)
    a.add_argument('--labels',nargs='+',default=['base'])
    a.add_argument('--out',default='lab')
    opt=a.parse_args()
    os.environ['PING_LOFT']='1'
    if opt.mode=='rgb':
        assert opt.count%4==0 and len(opt.labels)==1
        os.environ['START']=str(opt.start)
        os.environ['POLICY']=opt.labels[0]
        main(opt.count//4,collect,opt.out+'.jsonl')
    else:
        s=Night(0,'')
        models={k:None if k=='base' else dict(np.load(k+'.npz')) for k in opt.labels}
        with open(f'{opt.out}{opt.part}.jsonl','w') as f:
            for seed in range(opt.start+opt.part,opt.start+opt.count,opt.parts):
                for kind in ['stock','random']:
                    for label,m in models.items():
                        print(json.dumps(one(s,seed,kind,label,m,None)),file=f,flush=True)
        s.ref.close()
        s.task.close()
