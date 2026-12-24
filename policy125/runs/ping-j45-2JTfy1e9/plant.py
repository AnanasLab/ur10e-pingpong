"""Simulated computed-torque servo. The payload estimate is constant in tool coordinates."""
import numpy as np, json, os
BLADE=os.getenv("BLADE","rally")
HALF=.006 if BLADE=="rally" else .0031
from pathlib import Path
import mujoco as mj
from scipy.spatial.transform import Rotation
from functools import lru_cache

servo=json.loads(Path('servo.json').read_text())
P=np.array([.1,-1.03,.16])
@lru_cache(None)
def getmodel(extra=0.):
    if extra:
        from scene import torqued
        return torqued(extra)
    return mj.MjModel.from_xml_path(BLADE+'.xml')
class Plant:
    def __init__(self,body=None,load_bias=0.,speed=1.,extra=0.,jitter=0.,friction=.45,drag=.1117,delay=None):
        self.m=m=getmodel(extra)
        self.d=d=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,0)
        self.ball=d.joint('free_ball')
        self.racket=d.joint('free_racket')
        self.tool=m.body('tool0').id
        if body is not None:
            self.ball.qpos[:3]=P+body[:3]
            self.ball.qvel[:]=body[3:]
        else:
            self.ball.qpos[:3]=P+[0,0,.47]
        self.drag=drag
        self.friction=friction
        mj.mj_forward(m,d)
        self.q=d.qpos[:6];self.v=d.qvel[:6]
        self.dt=m.opt.timestep
        self.substeps=int(os.getenv('SUB','1'))
        self.wn=servo['wn']*speed
        self.kp=self.wn**2
        self.kd=2*self.wn*servo['zeta']
        self.delay=(servo['delay_steps'] if delay is None else delay)+jitter
        self.delay=max(0.,self.delay)
        self.buf=np.tile(self.q,(int(self.delay)+4,1))
        self.mass=m.body('racket').mass[0]
        self.point=d.xmat[self.tool].reshape(3,3).T@(d.body('racket').xipos-d.xpos[self.tool])
        self.weight=np.array([0.,0.,9.81*(self.mass+load_bias)])
        self.eff=m.actuator_ctrlrange[:,1].copy()
        self.req=np.zeros(m.nv);self.torq=np.zeros(m.nv)
        self.target=np.zeros(6)
        self.peak=np.zeros(6);self.sat=0
        self.contact_pair=np.array([m.geom('obj_ball_0').id,m.geom('rubber').id])
        self.last=-1.
        self.impacts=[]
        self.h=0
        self.J=np.zeros((3,m.nv));self.Jr=self.J.copy()
        self.payload=self.mass+load_bias
        b=d.body('racket')
        rot=d.xmat[self.tool].reshape(3,3).T@b.ximat.reshape(3,3)
        self.I=rot@np.diag(m.body('racket').inertia)@rot.T*(self.payload/self.mass)
        self.vertical=[]
        self.log_vertical=False
        self.support=[]
        self.base_root=m.body_rootid[2]
        assert m.body(2).name=='shoulder_link' and not d.xpos[1].any()
    def face(self):
        M=self.racket.qpos
        B=Rotation.from_quat(M[[4,5,6,3]]).as_matrix()
        return M[:3]+B@[0.,-.129,HALF]-P,B[:,2]
    def step(self,goal):
        for result in self.solver_ticks(goal):pass
        return result
    def solver_ticks(self,goal):
        m,d=self.m,self.d
        self.buf[1:]=self.buf[:-1].copy()
        self.buf[0]=goal
        m.pair_friction[-1,:2]=self.friction
        first=0.
        for k in range(4):
            age=1+self.delay-.25*k
            idx=int(age);alpha=age-idx
            ref=self.buf[idx]*(1-alpha)+self.buf[idx+1]*alpha
            self.ball.qvel[:3]*=1-self.drag*self.dt*np.linalg.norm(self.ball.qvel[:3])
            sub=1
            if self.substeps>1 and self.ball.qpos[2]-self.racket.qpos[2]<.052:
                # Close to the tilted face: 2 ms controller, finer physics only.
                sub=self.substeps
                m.opt.timestep=self.dt/sub
            mj.mj_step1(m,d)
            self.req[:6]=self.kp*(ref-self.q)-self.kd*self.v
            mj.mj_mulM(m,d,self.torq,self.req)
            # Bias compensation plus the known static load. No future trajectory or ball inputs.
            # Known tool load lumped at the nominal grip. The actual racket stays free.
            R=d.xmat[self.tool].reshape(3,3)
            point=d.xpos[self.tool]+R@self.point
            mj.mj_jac(m,d,self.J,self.Jr,point,self.tool)
            f=self.weight+self.payload*(self.J@self.req)
            tau=R@(self.I@(R.T@(self.Jr@self.req)))
            mj.mj_applyFT(m,d,f,tau,point,self.tool,self.torq)
            drive=self.torq[:6]+d.qfrc_bias[:6]
            self.peak=np.maximum(self.peak,np.abs(drive))
            self.sat+=int(np.any(np.abs(drive)>self.eff))
            d.ctrl[:]=np.clip(drive,-self.eff,self.eff)
            impulse=np.zeros(6)
            for h in range(sub):
                if h:mj.mj_step1(m,d)
                mj.mj_step2(m,d)
                mj.mj_rnePostConstraint(m,d)
                w=d.cfrc_int[2]
                impulse+=w
                # Shift the wrench origin from subtree COM to the mounting plate.
                x,y,z=d.subtree_com[self.base_root]
                a,b,c=w[3:]
                impulse[0]+=y*c-z*b
                impulse[1]+=z*a-x*c
                impulse[2]+=x*b-y*a
                if self.log_vertical:self.vertical.append(self.ball.qvel[2])
                if d.time-self.last>.075 and self.ball.qpos[2]-P[2]<.16:
                    geom=d.contact.geom
                    a,b=self.contact_pair
                    if (((geom[:,0]==a)&(geom[:,1]==b))|((geom[:,1]==a)&(geom[:,0]==b))).any():
                        self.last=d.time
                        first=self.dt*(k+(h+1)/sub)
                        self.impacts.append(d.time)
            if sub>1:m.opt.timestep=self.dt
            if k==0:self.w8=impulse/sub
            else:self.w8+=impulse/sub
            if k==3:
                # Endpoint velocities: actual blade in contact, and nominal TCP at gripper.
                R=Rotation.from_quat(self.racket.qpos[[4,5,6,3]]).as_matrix()
                vr=self.racket.qvel[:3]+R@np.cross(self.racket.qvel[3:],[0,-.129,HALF])
                vtcp=self.J@d.qvel
                self.support.append(np.concatenate([self.w8*.25,vr,self.q,self.v,[first],self.buf[0]]))
            yield first
