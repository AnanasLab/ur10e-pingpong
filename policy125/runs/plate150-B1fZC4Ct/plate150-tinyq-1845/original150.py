"""Controller interface shared by the CPU simulator and the rendered YOLO evaluator.
No simulator truth in passive gate, flight fit, observation or action decoding.
"""
import numpy as np
from winter150 import Q,WIDTH,FACE,ctrl
from functools import lru_cache

@lru_cache(maxsize=1024)
def local_map(neutral):
    q=np.array(neutral)
    def pose(p):return ctrl.poses(np.r_[p,ctrl.target(Q,WIDTH)[6]])['tool0']
    T=pose(q)
    def geom(p):
        now=pose(p)
        r=now[:3,:3]@T[:3,:3].T
        return np.r_[now[:3,3]+r@(FACE-T[:3,3])-FACE,r[:2,2]]
    J=np.stack([geom(q+v) for v in np.eye(6)*1e-5],1)*1e5
    return J,J.T@np.linalg.inv(J@J.T+.001*np.eye(5))

class Player:
    def __init__(self,neutral):
        self.q0=neutral.copy()
        self.J,self.inv=local_map(tuple(neutral))
        self.frames=[]
        self.flight=0
        self.last=None
        self.falling=False
        self.last_rise=-1.
        self.history=[]
        self.prev=np.zeros(6)
        self.plan=None
    def update(self,obs):
        for packet in obs['updates']:
            hit=packet['ball']
            if hit is None:continue
            t,p,down=hit
            p=p-FACE-[0,0,.020]
            if self.last is not None:
                dt=t-self.last[0]
                if dt<=0:continue
                dz=p[2]-self.last[1][2]
                if dt<.085 and dz<-.012 and dz/dt<-.45:self.falling=True
                if (self.falling and down and .007<dt<.066 and dz>.010 and dz/dt>.6
                    and t-self.last_rise>.17 and -.09<p[2]<.19):
                    self.flight+=1
                    self.falling=False
                    self.last_rise=t
                    self.frames=[self.last] if self.last[1][2]<.11 else []
            self.last=(t,p)
            if self.flight:
                self.frames.append((t,p))
                if len(self.frames)>=2:self.fit(t)
        if self.plan is None:return
        t=obs['t']
        pos,v,stamp,cross,dest,incoming=self.plan
        age=t-stamp;eta=cross-t
        velocity=v-[0,0,9.81*age]
        predicted=pos+v*age-[0,0,4.905*age*age]
        self.eta=eta; self.dest=dest; self.vxy=v[:2]; self.incoming=incoming
        u=self.J@(obs['q']-self.q0);du=self.J@obs['dq']
        self.center=u[:3]
        current=np.r_[predicted*np.array([12,12,3]),velocity/2.5,dest*10,eta*3,age*6,incoming/2.4,
                      u*np.array([10,10,20,20,20]),du*np.array([4,4,4,2,2]),
                      (obs['q']-self.q0)*10,obs['dq']*4,self.prev]
        self.history.append(np.clip(current,-5,5))
        return np.concatenate([self.history[max(-len(self.history),-d-1)] for d in (0,3,8,15)]).astype('float32')
    def fit(self,t):
        pts=self.frames[-10:]
        dt=np.array([p[0]-t for p in pts])
        y=np.stack([p[1] for p in pts])
        y[:,2]+=4.905*dt**2
        w=dt-dt.mean()
        v=w@y/max(w@w,1.e-7)
        p=y.mean(0)-v*dt.mean()
        speed=np.sqrt(max(0,v[2]**2+19.62*p[2]))
        eta=(v[2]+speed)/9.81
        if speed<.65 or eta<-.02 or eta>.75:return
        self.plan=(p,v,t,t+eta,p[:2]+eta*v[:2],speed)
    def goal(self,raw):
        a=.72*self.prev+.28*np.tanh(raw)
        self.prev=a
        # Desired surface centre in the aligned local frame, plane normal and phase.
        aim=np.clip(.75*self.dest+.030*a[:2],-.072,.072)
        normal=np.clip(-.45*self.dest-.16*self.vxy+.052*a[3:5],-.083,.083)
        period=np.clip(2*self.incoming/9.81,.32,.6)
        phase=2*np.pi*(.153-self.eta-.072*a[5])/period
        amp=np.clip((2.47-.85*self.incoming)/1.85,.075,.33)
        z=.005+np.clip(.11*amp+.022*a[2],.002,.048)*np.sin(phase)
        delta=self.inv@np.r_[aim,z,normal]
        return np.clip(self.q0+delta,ctrl.MIN[:6],ctrl.MAX[:6])
def forward(obs,params):
    for w,b in zip(params[::2],params[1::2]):
        obs=obs@w.T+b
        if w is not params[-2]:obs=np.tanh(obs)
    return obs

