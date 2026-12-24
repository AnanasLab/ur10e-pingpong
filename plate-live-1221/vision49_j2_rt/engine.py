"""One serve, one RTDE stream after manual handover. No jaw commands."""
import gc,time,json
import numpy as np
from collections import deque
from contextlib import closing
import rally_transport as executor
from sorbonne.model import cameras
from plate import Q, FACE, SHIFT, WIDTH, ctrl, rally_controller
from player150 import Player,forward
from fusion import Tracker as RawTracker,CAMS,view,ray,OFF
from pathlib import Path
from adapt import Ballistic
from copy import copy
CAL=json.loads(Path(__file__).with_name('plate_lag_v2.json').read_text())
BASE_LAG=np.array([.070,.0673,.0805])

# Bound apparent diameter using the calibrated side ray through the nominal
# X plane. Use the short dimension to tolerate motion blur.
def oversized(j,box):
    c=CAMS[j]
    o,u=ray(j,box[:2]-.5+OFF[j])
    depth=(FACE[0]+SHIFT[0]-o[0])*(u@np.asarray(c['T'])[:3,2])/u[0]
    diameter=.040*max(c['K'][0][0],c['K'][1][1])
    return depth>0 and min(box[2],box[3])*depth>1.65*diameter

class SideDetections:
    """Filter fixed-camera crops before both stereo tracking and ray fitting."""
    def __init__(self):
        self.last={}
        self.size=0;self.wall=self.corner=self.jumps=self.isolated=0

    def clean(self,ts,det):
        result=det
        for j in (1,2):
            box=det[j]
            x,y,w,h,score=box
            if score<.25:continue
            if oversized(j,box):
                self.size+=1
            elif j==1 and (x-262)**2+(y-126)**2<36:
                self.wall+=1
            elif j==1 and (x-46)**2+(y-302)**2<16 and 27<=w<=39 and 27<=h<=39:
                # A stationary 30-36 px object at the bottom of the left crop.
                self.corner+=1
            else:
                last=self.last.get(j)
                if last is not None and 0<ts[j]-last[0]<=.060:
                    t,u,v,d=last
                    # 40 mm ball, allow 6 m/s apparent transverse travel,
                    # a diameter of centroid uncertainty and scale changes.
                    limit=max(d,w,h)*(1+150*(ts[j]-t))
                    if (x-u)**2+(y-v)**2>limit**2:
                        self.jumps+=1
                    else:
                        self.last[j]=(ts[j],x,y,max(w,h))
                        continue
                else:
                    self.last[j]=(ts[j],x,y,max(w,h))
                    continue
            if result is det:result=det.copy()
            result[j,4]=0.
        return result


class Tracker(RawTracker):
    # Reject incoherent 3D samples before they feed the velocity estimate.
    def __init__(self):
        super().__init__()
        self.outliers=0

    def push(self,ts,miss,boxes):
        falling=self.fall
        hit=super().push(ts,miss,boxes)
        if hit is None:return
        t,p,_=hit
        # XY stays slow even at a vertical reversal. Allow a full ball diameter
        # for triangulation error plus 1.5 m/s laterally and 4 m/s vertically.
        for at,prev in reversed(self.history[-5:-1]):
            dt=t-at
            if dt>.085:break
            d=p-prev
            if d[0]**2+d[1]**2>(.040+1.5*dt)**2 or abs(d[2])>.040+4*dt:
                self.history.pop()
                self.fall=falling
                self.outliers+=1
                return
        # Valid samples are strictly monotone. Retain all points still
        # eligible for the 85 ms fit plus the last four for the jump test.
        # Prune only after acceptance. Full telemetry lives in Rally.points.
        while len(self.history)>4 and t-self.history[0][0]>=.085:
            self.history.pop(0)
        return hit


class Rally:
    def __init__(self,source,neutral,mount,*,home_only=False,serve_q=None,delta_q=None):
        self.home_only=home_only
        self.delta_q=np.zeros(6) if home_only or delta_q is None else np.asarray(delta_q)
        self.source=source
        self.controller=rally_controller(mount)
        self.serve_q=neutral if home_only or serve_q is None else serve_q
        self.player=Player(neutral)
        self.weights=dict(np.load('vision49_j2/final.npz'))
        forward(np.zeros(314),self.weights)
        self.track=Tracker()
        self.filter=Ballistic(BASE_LAG-np.array(CAL['relative_lag_s']),FACE+source.shift)
        self.forecasts=[];self.side=SideDetections()
        self.first=None
        self.initial_points=deque(maxlen=1500)
        self.last_cross=None
        self.history=deque(maxlen=80)
        self.timings=[]
        self.log=[];self.points=[];self.calls=0;self.t=0.
        self.ready=False;self.reason='';self.next=0.
        self.lastpacket=None;self.why=''
        self.goal=self.serve_q.copy()
    def close(self):self.controller.close()
    def preview(self,x):
        guard=self.controller.guard
        issue=guard.path(x,x)
        if issue:
            raise RuntimeError('Исходная поза · '+issue)
        issue=guard.path(x,np.r_[self.serve_q,x[6]])
        if issue:raise RuntimeError('Выравнивание · '+issue)
    def reset(self,x):
        self.preview(x)
        self.controller.reset(x)
        self.start=x.copy()
        self.ref=None
        self.limited=0;self.leads=0;self.speedcaps=0
        self.b0=1/(1+np.tan(np.pi/125))
        self.b1=-2*self.b0*np.cos(2*np.pi*6.15/125)
        self.z1=self.z2=np.zeros(6)
    def filtered(self,c,target):
        # The actor observes the pre-notch reference, as in training.
        if self.ref is None:
            self.ref=copy(c)
        self.ref.step(target)
        # Filtering increments is equivalent to filtering position from
        # rest. Integrate from the last accepted command to avoid windup.
        u=self.ref.v[:6]
        y=self.b0*u+self.z1
        self.z1=self.b1*(u-y)+self.z2
        self.z2=self.b0*u-(2*self.b0-1)*y
        velocity=np.r_[y,0.]
        self.prior=c.x[:6]+y*ctrl.PROFILE.dt
        # Certify the actual filtered segment and stop path. If filtering
        # demands extra acceleration, approach it with the stock planner.
        proposal=copy(c)
        limits=np.array([6.,6.,6.,9.,9.,6.])*ctrl.PROFILE.dt
        dv=velocity[:6]-c.v[:6]
        if np.any(np.abs(dv)>limits):
            self.limited+=1
            velocity[:6]=c.v[:6]+np.clip(dv,-limits,limits)
        issue=c.check_step(c.x,c.v,velocity)
        if issue=='dynamics':
            self.speedcaps+=1
            proposal.step(target)
        elif issue:
            proposal.brake(issue)
        else:
            proposal.commit(velocity)
        return proposal
    def vision(self,x,t):
        for received,stamp,det in self.source.read(self.epoch+t):
            self.lastpacket=received-self.epoch
            # Shared shift relative to UR, then inter-camera residuals in ray fit.
            ts=stamp-self.epoch-BASE_LAG+CAL['common_shift_s']
            if min(ts)<0 or not np.isfinite(det).all():continue
            det=self.side.clean(ts,det)
            arm=next((v for at,v in reversed(self.history) if at<=ts[0]+self.filter.delta[0]),self.history[0][1])
            CAMS[0]['T']=cameras(ctrl.poses(arm))['wrist']
            hit=self.track.push(ts,det[:,4]<=0,det)
            if hit is not None:
                at,p,down=hit
                if not np.isfinite(p).all():continue
                point=[at,*p,down]
                self.points.append(point)
                if self.first is None:self.initial_points.append(point)
                self.player.last=(at,p-self.filter.origin-[0,0,.020])
            rays=[]
            for j,box in enumerate(det):
                uv=view(j,box)
                if uv is not None:rays.append((ts[j],j,*ray(j,uv)))
            # Single rays cannot establish depth. Test against the current
            # flight only in free flight, away from an impending reversal.
            if len(rays)==1 and self.filter.plan is not None:
                tm,j,o,u=rays[0]
                pos,vel,stamp,cross,_,_=self.filter.plan
                dt=tm+self.filter.delta[j]-stamp
                if 0<dt<.20 and cross-stamp-dt>.10:
                    expected=pos+dt*vel
                    expected[2]-=4.905*dt*dt
                    if expected[2]>.14:
                        rel=expected+self.filter.origin+[0.,0.,.020]-o
                        # Two ball diameters of transverse error allowance.
                        if np.linalg.norm(rel-u*(u@rel))>.080:
                            rays=[]
                            self.side.isolated+=1
            self.player.plan=self.filter.push(rays,hit)
            self.player.flight=self.filter.flight
            if self.first is None and self.filter.start is not None:
                first=min(self.initial_points,key=lambda row:abs(row[0]-self.filter.start))
                self.first=np.array(first[1:4])-self.filter.origin-[0,0,.020]
    def decide(self,x,dq):
        c=self.ref if self.ref is not None else self.controller
        t=self.t-self.armed
        if t-self.lastpacket>.15:
            self.reason='прервался поток камер';return
        obs=dict(t=t,q=x[:6],dq=dq,ref=c.x[:6],dref=c.v[:6],updates=[])
        s=self.player.encode(obs)
        a=self.player
        if s is None:
            # A new rebound clears the previous fit. Do not lose the
            # existing ball-loss deadline while waiting for fresh rays.
            if self.calls and (a.last[1][2]<-.098 or t>self.last_cross+.19):
                self.reason='мяч ушёл'
            return
        if self.calls==0:
            # One passive bounce near this plate, never a hand motion at release height.
            first=self.first
            if np.linalg.norm(first[:2],ord=np.inf)>.10 or abs(first[2])>.11:
                self.reason='первый отскок вне пластины';return
        if a.last[1][2]<-.098 or t>a.plan[3]+.19:
            self.reason='мяч ушёл';return
        _,v,stamp,cross,dest,incoming=a.plan
        self.last_cross=cross
        self.forecasts.append([t,a.flight,stamp,cross,*dest,*v,incoming])
        y=forward(s,self.weights)[:6]
        if not np.isfinite(y).all():raise RuntimeError('Нет корректной команды')
        self.goal=a.goal(y)+self.delta_q
        self.calls+=1
    def control(self,r,age):
        self.t=age
        return None if self.reason else ()
    def drive(self,x,dq,keys,*,deadline,publish):
        entered=time.monotonic()
        cpu=time.thread_time()
        c=self.controller
        if not self.ready:
            u=min(1.,self.t/1.2)
            self.goal=self.serve_q if u>=1 else self.start[:6]+(self.serve_q-self.start[:6])*(u*u*(3-2*u))
            if u>=1 and np.max(np.abs(x[:6]-self.serve_q))<.002 and not np.any(c.v):
                self.ready=True;self.armed=self.t;self.next=self.t
                if self.home_only:
                    self.reason='возврат в home'
                else:
                    self.source.reset()
                    self.epoch=self.source.epoch
                    self.lastpacket=0.
                    print('ГОТОВ. Одна подача с 30 см по центру из-за границы зоны. Первый отскок пассивный.',flush=True)
            elif self.t>4:
                self.reason='не удалось выровнять ракетку'
        if self.ready:self.history.append((self.t-self.armed,x.copy()))
        # Consume only packets already available at this servo tick, so
        # two camera frames need not be fitted on one 60 Hz decision.
        if self.ready and not self.home_only:
            self.vision(x,self.t-self.armed)
        seen=time.monotonic()
        if self.ready and not self.home_only and self.t>=self.next-1.e-6:
            self.next=max(self.next+1/60,self.t+.001)
            self.decide(x,dq)
        decided=time.monotonic()
        if self.reason:
            c.brake('cancel')
        else:
            # Keep the next servo reference inside the URScript 0.05 rad
            # vector tracking envelope, including the stand reaction time.
            target=np.r_[self.goal,x[6]]
            if self.calls:
                proposal=self.filtered(c,target)
            else:
                proposal=copy(c)
                proposal.step(target)
            ahead=proposal.x[:6]-x[:6]+ctrl.PROFILE.reaction_s*(proposal.v[:6]-dq)
            # The encoder may still be catching up while the reference
            # reverses. Compare TCP lead to a command at training speed
            # over the servo lookahead plus the stand reaction interval.
            J=ctrl.jac(ctrl.poses(x))[:3]
            lead=J@(proposal.x[:6]-x[:6])
            window=ctrl.PROFILE.reaction_s+executor.runtime.LOOKAHEAD_S
            if (np.linalg.norm(ahead)>.05 or
                (np.linalg.norm(lead)>window*ctrl.PROFILE.tcp_speed and
                 lead@(J@proposal.v[:6])>0)):
                proposal=copy(c)
                self.leads+=1
                proposal.step(x)
            c.commit(proposal.v,proposal.why)
            if self.ref is not None and np.max(np.abs(c.x[:6]-self.prior))>1.e-12:
                # The stock tracking or dynamics guard intervened.
                # Continue from the reference that was actually accepted.
                self.ref=copy(c)
            if np.linalg.norm(c.x[:6]-x[:6])>.05:
                raise RuntimeError('Отклонение от команды UR')
        issue=c.braking_path(x,np.r_[dq,0.]) or c.guard.path(x,c.x)
        if issue:raise RuntimeError('Winter · '+issue)
        goal=c.x[:6].copy()
        prepared=time.monotonic()
        sent=publish(goal,deadline=deadline)
        self.timings.append((self.t,deadline-entered if deadline is not None else np.nan,seen-entered,decided-seen,prepared-decided,time.monotonic()-entered,time.thread_time()-cpu,sent))
        if not sent:raise TimeoutError('Пропущен такт RTDE')
        self.log.append([self.t,self.calls,self.player.flight,*x[:6],*dq,*goal,*self.goal])
        self.why=c.why
        if c.blocked:self.reason='Winter · '+c.why
        return goal

def rally(connect,pos,source,neutral,mount,path,*,home_only=False,serve_q=None,delta_q=None):
    with closing(Rally(source,neutral,mount,home_only=home_only,serve_q=serve_q,delta_q=delta_q)) as run:
        from rally_stream import Recorder, Channel
        journal=Recorder(path,executor.load_arrays,neutral=neutral,serve_q=run.serve_q,
                         active_delta_q=run.delta_q,lag_s=CAL["lag_seconds"])
        run.timings=Channel(journal,"timing_s")
        run.log=Channel(journal,"steps")
        run.points=Channel(journal,"points")
        run.forecasts=Channel(journal,"forecasts")
        run.filter.recovered=Channel(journal,"recovered_turns")
        gc.collect();gc.disable()
        end=None;peak=0.;peak_j=np.zeros(6);failure=''
        def observe(r):
            nonlocal peak
            peak=max(peak,r['speed'])
            np.maximum(peak_j,np.abs(r['v']),out=peak_j)
            journal.add('feedback',(r['t'],*r['q'],*r['v'],r['speed'],r['running']))
            journal.add("loads",r["loads"])
        try:
            end=executor.session(connect,pos,run.control,lambda *a:None,observe=observe,planner=run)
        except Exception as exc:
            failure=str(exc)
            raise
        finally:
            gc.enable()
            summary=dict(lead_guard=getattr(run,"leads",0),speed_guard=getattr(run,"speedcaps",0),notch_limited=getattr(run,'limited',0),bias_updates=run.filter.updates,stopped=end is not None,reason=failure or run.reason,peak_tcp=peak,peak_joint_rad_s=peak_j.round(5).tolist(),
                         wrist_ray_rejections=run.filter.wrist_rejected,xyz_rejections=run.track.outliers,size_rejections=run.side.size,wall_rejections=run.side.wall,corner_rejections=run.side.corner,jump_rejections=run.side.jumps,isolated_rejections=run.side.isolated,
                         decisions=run.calls,flights=run.player.flight)
            (path/'summary.json').write_text(json.dumps(summary,ensure_ascii=False))
            print(summary)
            journal.finish()
        if home_only and run.reason!='возврат в home':raise RuntimeError(run.reason or 'Выравнивание не завершено')
        if path.name!='coarse':print('Остановка подтверждена UR. Захват остаётся зажатым.')



