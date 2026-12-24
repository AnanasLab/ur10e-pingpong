"""On-policy rollouts. All true quantities below stay in sensor simulation, reward or diagnostics."""
import numpy as np,json
from pathlib import Path
from impact150 import touching
from winter150 import Bench,episode,FACE,ctrl,WIDTH,Q,TIMING
from player150 import Player,forward
from projection import CAMS,project
from fusion import Tracker,DELAY,OFF
from sorbonne.model import cameras
from functools import lru_cache
import cv2 as cv
cv.setNumThreads(1)
@lru_cache(None)
def mounts():
    return [json.loads(r) for r in Path('mounts150.jsonl').read_text().splitlines()]
class Sensor:
    def __init__(self,c,rng):
        self.c=c; self.rng=rng;self.pending=[]
        self.track=Tracker()
        self.off=np.array(c['phase_camera'])
        self.lag=np.array(c['camera_ms'])*.001
        self.blur=np.minimum(.01667,np.array(c['exposure_ms'])*.001)
        self.sigma=np.array([[.15,.33],[.23,.28],[.19,.27]])
        self.bias=rng.normal(size=(3,2))*.35
        self.miss=np.array(c['drop'])
        self.jitter=np.array(c['jitter'])
    def add(self,time,old,x,q,velocity):
        c=self.c;rng=self.rng
        offset=np.clip(self.off+rng.normal(size=3)*self.jitter*.001,0,time[1]-time[0])
        stamps=time[0]+offset
        w=offset/(time[1]-time[0])
        miss=rng.random(3)<self.miss
        boxes=np.zeros((3,5))
        wrist=cameras(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))['wrist']
        CAMS[0]['T']=wrist
        noise=rng.normal(size=(3,2))
        for j in range(3):
            if miss[j]:continue
            p=old+(x-old)*w[j]
            T=np.asarray(CAMS[j]['T']);z=(p-T[:3,3])@T[:3,2]
            if z<.025:continue
            uv=project(p[None],j)[0]-OFF[j]+.5
            size=240 if j==0 else 320
            d=CAMS[j]['K'][0][0]*.04/z
            spread=np.linalg.norm(velocity)*self.blur[j]*d/.04
            uv+=self.bias[j]+noise[j]*(self.sigma[j]+.045*spread)
            lo=np.clip(uv-d*.5,0,size);hi=np.clip(uv+d*.5,0,size)
            if np.min(hi-lo)<.50*d:continue
            boxes[j,:2]=(hi+lo)/2;boxes[j,2:4]=hi-lo;boxes[j,4]=.9
        eta=stamps+self.lag+rng.normal(size=3)*.0024
        det=.001*np.interp(rng.random(),[0,.1,.5,.9,1],[3,*TIMING['packet_age_ms'],22])
        self.pending.append((max(eta[~miss],default=max(eta))+det,stamps,miss,boxes,wrist))
    def read(self,t):
        out=[]
        while self.pending and self.pending[0][0]<=t:
            _,ts,miss,box,T=self.pending.pop(0)
            CAMS[0]['T']=T
            out.append(dict(ball=self.track.push(ts,miss,box)))
        return out
def rollout(job):
    seed,params,std,horizon,valid=job
    rng=np.random.default_rng(seed+9057)
    a=mounts()
    mount=a[seed%40] if valid else a[rng.integers(40,len(a))]
    c=episode(seed)
    for k in ('deg','offset_mm'):c[k]=mount[k]
    b=Bench(c,contact_hz=24000 if valid else 16000)
    try:
        held=b.grip()
        neutral=np.array(mount['goal']);b.goal=neutral
        for i in range(160):b.advance()
        b.base=b.d.time;b.place_ball(0.)
        player=Player(neutral)
        camera=Sensor(c,rng)
        base=b.support[-1][:6].copy()
        last_accel=np.zeros(3);prev_v=b.support[-1][6:9].copy()
        X=[];A=[];R=[];Z=[];centers=[];rise=None;blocked=0;bad_start=False
        last_action=np.zeros(6);first=None;hitno=0;peak=0.;peak_time=None;controlled=0
        costs=np.zeros(4);peaks=np.zeros(4);ns=0
        prev_qd=b.v.copy();last_a=np.zeros(6);base_v=np.zeros(6)
        joint2=np.zeros(6);joint_acc2=np.zeros(6);extra=np.zeros(5)
        max_extra=np.zeros(5);why={};prev_motion=np.zeros_like(b.d.qvel);momentum=np.zeros_like(b.d.qvel)
        stop='horizon'
        charges=np.zeros(4)
        scores=np.zeros(4)
        first_cost=first_score=None
        for k in range(int((c['delay']+1.)*60)+horizon):
            t=b.d.time-b.base
            obs=dict(t=t,q=b.q,dq=b.v,ref=b.control.x[:6],dref=b.control.v[:6],updates=camera.read(t))
            state=player.update(obs)
            reward=0.
            if state is not None:
                if rise is None:
                    rise=t
                    bad_start=not b.impacts or t<b.impacts[0]-b.base
                y=forward(state,params)
                raw=y[:6]+rng.normal(size=6)*std
                goal=player.goal(raw)
                b.queued.append((t+float(rng.choice(DELAY)),goal))
                X.append(state);A.append(raw)
                reward=-.001*np.sum((last_action-player.prev)**2)-.00035*np.sum(player.prev**2)
                charges[0]-=reward
                last_action=player.prev.copy()
            old=b.ball.qpos[:3].copy()
            while b.d.time-b.base+1e-8<(k+1)/60:
                s=b.advance()
                blocked+=int(b.control.blocked)
                if b.control.why:why[b.control.why]=why.get(b.control.why,0)+1
                d=b.support[-1]
                load=d[:6]-base
                acc=(d[6:9]-prev_v)/.008;jerk=(acc-last_accel)/.008
                prev_v=d[6:9];last_accel=acc
                cost=(load[:3]@load[:3]/144+load[3:]@load[3:]/225+acc@acc/9+jerk@jerk/90000)
                reward-=.0015*min(cost,25)+.02*int(b.control.blocked)
                if rise is not None:charges[1]+=.0015*min(cost,25)+.02*int(b.control.blocked)
                qd=b.v.copy()
                qa=(qd-prev_qd)/.008;qj=(qa-last_a)/.008
                prev_qd=qd;last_a=qa
                if rise is not None:
                    # Residual actuator torques after bias and nominal weight support.
                    tau=b.d.ctrl[:6]-b.d.qfrc_bias[:6]-b.J[2,:6]*b.weight[2]
                    terms=np.array([load[:3]@load[:3],load[3:]@load[3:],tau[:3]@tau[:3],tau[3:]@tau[3:]])
                    costs+=terms;peaks=np.maximum(peaks,terms);ns+=1
                    # Soft scales in Nm for upper arm and wrist. No change to limits.
                    reward-=.0015*(terms[2]/(2.**2)+terms[3]/(1.**2))
                    charges[2]+=.0015*(terms[2]/(2.**2)+terms[3]/(1.**2))
                    # Reflected inertia in the actual configuration. Only proximal motion
                    # contributes to this term. Penalise braking as well as acceleration.
                    prev_motion[:3]=qd[:3]
                    from winter150 import mj
                    mj.mj_mulM(b.m,b.d,momentum,prev_motion)
                    energy=.5*qd[:3]@momentum[:3]
                    brake=np.maximum(-qd[:3]*tau[:3],0.).sum()
                    jcost=qj[:3]@qj[:3]
                    va=qa[:3]@qa[:3]
                    extra_step=np.array([energy,brake,va,jcost,jerk@jerk])
                    extra+=extra_step;max_extra=np.maximum(max_extra,extra_step)
                    joint2+=qd*qd;joint_acc2+=qa*qa
                    reward-=.0015*(energy/.04+brake/.20+va/2.+jcost/2500.)
                    charges[3]+=.0015*(energy/.04+brake/.20+va/2.+jcost/2500.)
                if len(b.impacts)>hitno:
                    hitno=len(b.impacts)
                    if first is None:first=b.impacts[0]-b.base
                    elif rise is not None and b.impacts[-1]-b.impacts[-2]>.17:
                        controlled+=1
                        off=(s['R'].T@(s['ball'][:3]-s['x']))[:2]
                        dist=np.linalg.norm(off);centers.append(float(dist))
                        reward+=.65*np.exp(-(dist/.044)**2)
                        scores[0]+=.65*np.exp(-(dist/.044)**2)
                        peak=0.;peak_time=b.impacts[-1];launch_z=s['x'][2]+.020
                        waiting_exit=True
                if peak_time is not None and waiting_exit and not touching(b):
                    # Only score after separation, regardless of controller tick phase.
                    waiting_exit=False
                    vz=b.ball.qvel[2]
                    reward+=1.2*np.exp(-((vz-2.47)/.48)**2)-.36*min(1.,np.linalg.norm(b.ball.qvel[:2])/.35)
                    landing=s['ball'][:2]-FACE[:2]+b.ball.qvel[:2]*max(0.,2*vz/9.81)
                    reward+=.32*np.exp(-(np.linalg.norm(landing)/.065)**2)
                    scores[1]+=1.2*np.exp(-((vz-2.47)/.48)**2)-.36*min(1.,np.linalg.norm(b.ball.qvel[:2])/.35)
                    scores[2]+=.32*np.exp(-(np.linalg.norm(landing)/.065)**2)
                if peak_time is not None and not waiting_exit:
                    peak=max(peak,s['ball'][2]-launch_z)
                    if b.ball.qvel[2]<=0:
                        Z.append(float(peak))
                        reward+=1.8*np.exp(-((peak-.30)/.055)**2)+.85*min(1,peak/.30)-.35
                        scores[3]+=1.8*np.exp(-((peak-.30)/.055)**2)+.85*min(1,peak/.30)-.35
                        if first_score is None:first_score=scores.tolist();first_cost=charges.tolist()
                        peak_time=None
            now=b.d.time-b.base
            camera.add((t,now),old,s['ball'][:3],s['q'],b.ball.qvel[:3])
            if state is not None:R.append(reward)
            if s['ball'][2]<s['x'][2]-.078:
                stop='drop';break
            if len(X)>=horizon:break
            if controlled>=10 and peak_time is None:stop='ten';break
        if first_score is None:first_score=scores.tolist();first_cost=charges.tolist()
        row=dict(first_cost=first_cost,first_score=first_score,charges=charges.tolist(),scores=scores.tolist(),target_rms_rad=np.sqrt(np.mean(np.square(A),0)).tolist() if A else None,
           qd_rms=np.sqrt(joint2/max(ns,1)).tolist(),qa_rms=np.sqrt(joint_acc2/max(ns,1)).tolist(),
           motion=(extra/max(ns,1)).tolist(),motion_peak=max_extra.tolist(),why=why,load_rms=np.sqrt(costs/max(ns,1)).tolist(),load_peak=np.sqrt(peaks).tolist(),seed=seed,mount=mount['seed'],steps=len(X),hits=controlled,passive=first is not None,early=bad_start,
           lead=None if rise is None or first is None else round((rise-first)*1000,1),heights=Z,center=centers,blocked=blocked,
           held=held and b.supported(),sat=int(b.sat),ret=float(sum(R)),end=stop)
        return np.asarray(X,dtype=np.float32),np.asarray(A,dtype=np.float32),np.asarray(R,dtype=np.float32),row
    finally:b.close()

