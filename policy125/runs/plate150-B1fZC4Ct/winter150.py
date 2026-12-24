"""Sorbonne Winter task. Public state is controller state and delayed RGB only."""
import os, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from dynamics150 import Plant,mj
from plate import FACE,GRIP,WIDTH
from sorbonne_control import control as ctrl
from functools import lru_cache
TIMING=json.loads(Path('timing.json').read_text())
DRIVES=json.loads(Path('drives.json').read_text())
DAMP,E=np.loadtxt('local24.csv',delimiter=',').T
Q=np.load('qwin.npy')
@lru_cache(None)
def jaw(width):
    f=ctrl.poses(ctrl.target(Q,width))
    return {k:np.linalg.inv(f[par])@f[k] for k,par in fingers()}
@lru_cache(None)
def fingers():
    from sorbonne.model import ARM
    return [(b['name'],b['parent']) for b in ARM['bodies'] if 'finger' in b['name'] or 'knuckle' in b['name']]
def matrix(q):
    return Rot.from_quat(np.roll(q,-1)).as_matrix()
def episode(seed):
    rng=np.random.default_rng(seed)
    u=rng.uniform
    r=float(.033*rng.random()**.5);phi=u(0,2*np.pi)
    # Position before finger closure, in the pad frame. Z is insertion depth.
    return dict(seed=seed,offset_mm=u([-20,-20,-4],[20,20,4]).tolist(),deg=u(-3,3,3).tolist(),
        delay=u(2,10),height=u(.30,.58),xy=[r*np.cos(phi),r*np.sin(phi)],
        velocity=u([-.055,-.055,-.035],[.055,.055,.015]).tolist(),spin=u(-7,7,3).tolist(),phase=u(0,2*np.pi,3).tolist(),
        e=u(.8,.9),field=rng.uniform(-1,1,(5,5)).tolist(),mu=.30*u(.7,1.3),torsion=.0004*u(.7,1.3),
        response=DRIVES[rng.integers(len(DRIVES))]['params'],drag=u(.090,.134),
        exposure_ms=[TIMING[str(j)]['ms'][1]*u(.8,1.2) for j in range(3)],
        camera_ms=(np.array([70,67.3,80.5])+u(-8,8,3)).tolist(),
        gamma=u(.8,1.22,3).tolist(),wb=u(.86,1.14,(3,3)).tolist(),gain=u(.83,1.17,3).tolist(),
        jitter=u(0,.35,3).tolist(),drop=u(.002,.026,3).tolist(),phase_camera=u(0,.016,3).tolist())
def field(c,x,y):
    # Smooth bounded lattice fixed on this particular paddle, hidden from observations.
    a,b=np.clip((np.array([x,y])/.075+1)*2,0,3.999999)
    i,j=int(a),int(b); u,v=a-i,b-j
    u*=u*(3-2*u);v*=v*(3-2*v)
    z=c['field']
    return c['e']+.03*((1-u)*((1-v)*z[i][j]+v*z[i][j+1])+u*((1-v)*z[i+1][j]+v*z[i+1][j+1]))
class Bench(Plant):
    def __init__(self,c,*,contact_hz=16000):
        super().__init__(friction=c['mu'],drag=c['drag'],delay=c['response'][2])
        self.cfg=c
        self.wn,z,_=c['response'];self.kp=self.wn**2; self.kd=2*self.wn*z
        self.m.pair_solref[-1,0]=-4e6;self.m.pair_solimp[-1,:2]=.985
        self.m.pair_friction[-1,2]=c['torsion']
        self.trace=[];self.exit_contact=None;self.track_collision=False
        self.nsteps=0;self.schedule="half";self.gap_limit=.011
        if contact_hz<500 or contact_hz%500:raise ValueError("contact_hz must be a positive multiple of 500")
        self.substeps=int(contact_hz//500)
        self.in_hand=True
        self.last_e=None; self.bounce=[]
        self.ids=[self.m.geom('arm_'+s+'_inner_finger_pad').id for s in ('left','right')]
        self.control=ctrl.Controller()
        self.control.reset(ctrl.target(Q,WIDTH))
        self.queued=[];self.goal=Q.copy()
        self.base=self.d.time
        self.captures=[]
    def refine(self):
        if self.schedule=="fixed":return True
        if self.schedule=="legacy":return self.ball.qpos[2]-self.racket.qpos[2]<.052
        diff=self.ball.qpos[:3]-self.racket.qpos[:3]
        gap=self.R[:,2]@diff-.020
        reach=self.dt*(np.linalg.norm(self.ball.qvel[:3]-self.racket.qvel[:3])+.12*np.linalg.norm(self.racket.qvel[3:]))
        return -.018<gap<max(self.gap_limit,reach+.002)
    def contact_model(self):
        if self.ball.qpos[2]-self.racket.qpos[2]>.052:return
        x,y,_=self.R.T@(self.ball.qpos[:3]-self.racket.qpos[:3])
        self.last_e=field(self.cfg,x,y)
        self.m.pair_solref[-1,1]=-np.interp(self.last_e,E[::-1],DAMP[::-1])
    @property
    def R(self):return matrix(self.racket.qpos[3:])
    def support_hand(self):
        f=self.d.body("racket").xfrc_applied;f[:]=0
        if self.in_hand:
            f[:3]=[0,0,9.81*self.mass]-6*self.racket.qvel[:3]
            f[3:]=-.05*self.R@self.racket.qvel[3:]
    def setwidth(self,width):
        for name,A in jaw(width).items():
            b=self.m.body(name)
            b.pos[:]=A[:3,3];b.quat[:]=np.roll(Rot.from_matrix(A[:3,:3]).as_quat(),1)
    def supported(self):
        contacts=self.d.contact.geom
        g=self.m.geom('obj_racket_0').id
        return all(np.any(((contacts[:,0]==i)&(contacts[:,1]==g))|((contacts[:,0]==g)&(contacts[:,1]==i))) for i in self.ids)
    def grip(self):
        cfg=self.cfg
        A=Rot.from_euler('xyz',cfg['deg'],degrees=True)
        self.racket.qpos[:3]=FACE+GRIP+np.asarray(cfg['offset_mm'])*.001-A.apply(GRIP)
        self.racket.qpos[3:]=np.roll(A.as_quat(),1)
        self.setwidth(.092)
        for _ in range(24):
            mj.mj_forward(self.m,self.d)
            if self.d.ncon==0:break
            self.racket.qpos[2]+=.0005
        self.seating_z=float(self.racket.qpos[2]-FACE[2])
        for k in range(151):
            width=round(max(WIDTH,.092-(.092-WIDTH)*k/100),7)
            if k<=100:self.setwidth(width)
            self.in_hand=k<101
            self.ball.qpos[:3]=FACE+[0,0,.50];self.ball.qvel[:]=0
            self.step(Q)
        self.base=self.d.time
        self.impacts.clear()
        return self.supported()
    def state(self):
        return dict(x=self.racket.qpos[:3].copy(),R=self.R.copy(),ball=self.ball.qpos.copy(),q=self.q.copy())
    def place_ball(self,t):
        c=self.cfg
        tremor=np.array([.0015,.0015,.002])*np.sin([1.,1.,1.]*np.array([8.,11.,13.])*t+c['phase'])
        self.ball.qpos[:3]=FACE+np.r_[c['xy'],c['height']+.020]+tremor
        self.ball.qvel[:]=0
    def advance(self):
        # The release is never part of policy input.
        c=self.cfg
        t=self.d.time-self.base
        while self.queued and self.queued[0][0]<=t:
            self.goal=self.queued.pop(0)[1]
        self.control.step(ctrl.target(self.goal,WIDTH))
        for sub,hit in enumerate(self.solver_ticks(self.control.x[:6])):
            if t<c['delay']:
                self.place_ball(min(t+.002,c['delay']))
                if t+.002>=c['delay']:
                    self.ball.qvel[:]=c['velocity']+c['spin']
            t+=.002
        return self.state()
    def close(self):self.control.close()
