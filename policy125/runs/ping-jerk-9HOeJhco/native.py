"""One articulated MuJoCo robot per active episode. The policy only sees robot feedback and noisy tracked bearings."""
from plant import *
import torch as t
import os
class Worlds:
    def __init__(self,env):
        self.n=env.n
        self.active=np.ones(self.n,dtype=bool)
        self.err=np.zeros((self.n,2))
        self.rec={}
        self.prev=np.tile([[0.,0.,0.,0.,0.,1.]],(self.n,1))
        self.body=env.body.numpy().copy()
        self.params=env.params.numpy().copy()
        self.plants={}
        self.store=os.environ.get('STORE','')=='yes'
        self.extra=float(os.getenv('EXTRA','0'))
        self.bias=float(os.getenv('BIAS','0'))
        self.speed=float(os.getenv('BAND','1'))
        self.damping=float(os.getenv('DAMP',-getmodel().pair_solref[-1,1]))
        self.contact=np.zeros((self.n,17),dtype=np.float32)
        env.arm.worlds=self
        if os.getenv('LABSTEP'):
            import labstep
            labstep.attach(self)
        if os.getenv("LIVE"):
            from rgb_client import Tracker
            self.reader=Tracker()
    def move(self,goals):
        ids=np.flatnonzero(self.active)
        self.old=self.prev.copy()
        q=np.tile(getmodel().key_qpos[0,:6],(self.n,1))
        v=np.zeros_like(q)
        self.contact.fill(0)
        for i in ids:
            if i not in self.plants:
                pr=self.params[i]
                p=Plant(self.body[i],load_bias=self.bias,speed=self.speed,extra=self.extra,jitter=pr[5],friction=pr[2],drag=pr[1])
                p.m.pair_solref[-1,1]=-self.damping
                self.plants[i]=p
                self.rec[i]=[]
            p=self.plants[i]
            if hasattr(self,'envs'):
                import labstep
                when=labstep.step(self,i,p,goals[i])
            else:when=p.step(goals[i])
            q[i]=p.q;v[i]=p.v
            surf,n=p.face()
            self.prev[i,:3]=surf;self.prev[i,3:]=n
            data=self.contact[i]
            data[:3]=p.ball.qpos[:3]-P
            data[3:9]=p.ball.qvel
            data[9:15]=self.prev[i]
            data[15:]=int(when>0),when
            if self.store and len(self.rec[i])<1800:
                self.rec[i].append(np.concatenate([p.d.qpos,p.v,p.d.ctrl,goals[i],[p.d.time,when]]))
        return t.from_numpy(q).float(),t.from_numpy(v).float()
    def advance(self,angles,nominal):
        ids=np.flatnonzero(self.active)
        self.err[ids,0]=np.maximum(self.err[ids,0],np.linalg.norm(self.prev[ids,:3]-(nominal[0]+(HALF-.006)*nominal[1]).numpy()[ids],axis=1))
        self.err[ids,1]=np.maximum(self.err[ids,1],np.linalg.norm(self.prev[ids,3:]-nominal[1].numpy()[ids],axis=1))
        return (*t.tensor(self.old,dtype=t.float32).split(3,1),*t.from_numpy(self.contact.copy()).split([3,3,3,3,3,1,1],1))
    def save(self,out):
        np.savez_compressed(out+'-support.npz',**{str(i):np.array(p.support) for i,p in self.plants.items()})
        a=np.zeros((self.n,7))
        for i,p in self.plants.items():
            a[i,:6]=p.peak;a[i,6]=p.sat
        if self.store:
            np.savez_compressed(out+'-trace.npz',**{str(i):np.array(v) for i,v in self.rec.items()})
        if hasattr(self,'envs'):
            import labstep
            labstep.report(self,out)
        if hasattr(self,"reader"):self.reader.close()
        return a
