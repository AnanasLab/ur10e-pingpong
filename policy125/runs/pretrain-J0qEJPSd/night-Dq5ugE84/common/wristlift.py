"""Vertical stroke with phase updates from delayed image measurements. Sorbonne Lab only."""
import numpy as np
from types import SimpleNamespace
from policy import directions,position,detect
from drive import ctrl,tool,DT,P,jac,inverse_approach
G=9.81
def clip(x,a,b):return max(a,min(x,b))
def track(c,o,vxy,vz,normal,beta=.5):
    J=jac(c);cur=o['dq'];v=J@cur;n=-c.frames['tool0'][:3,1]
    acc=np.clip(115*(n[:2]-normal)[::-1]*[1,-1]-16*v[3:5],-1.6,1.6)
    # Couple wrist roll to vertical travel. Restore the normal near contact.
    az=clip((vz-v[2])/DT,-2.25,2.25)
    acc[0]=np.clip(acc[0]-beta*(115*(tool(c)[2]-P[2])+16*v[2]),-1.45,1.45)-beta*az
    dv=np.r_[np.clip(vxy-v[:2],-.64*DT,.64*DT),az*DT,acc*DT,-v[5]]
    return inverse_approach(o,cur+np.linalg.solve(J,dv))
def triangular(phi):
    r=phi%1.
    if r<.5:return 1-4*r,r-2*r*r
    return 4*r-3,2*r*r-3*r+1
class Loft:
    def __init__(self,height=.30,amax=2.10,kp=.23,kv=.115,ec=.899,cal=.00354864,phase=.0,amp=1.0):
        self.height=height;self.amax=amax;self.kp=kp;self.kv=kv;self.ec=ec
        self.cal=cal;self.phase=phase;self.amp=amp;self.reset()
    def reset(self):
        self.frames=[];self.logs=[];self.pred=[];self.last=-1;self.total=0;self.found=0;self.tilt=np.zeros(2)
        self.vxy=np.zeros(2);self.xy=np.zeros(2);self.txy=0
        self.start=-.19;self.T=.32;self.end=.13;self.V=.129;self.index=0
        self.history=[];self.up=None;self.lastRise=-1.
    def take(self,t,x,now):
        self.total+=1
        if not np.isfinite(x).all() or np.linalg.norm(x[:2])>.14 or x[2]>.217 or x[2]<-.04:return
        if self.history:
            prev,z=self.history[-1];d=t-prev
            if d<.042 and (x[2]-z[2]>.006 and z[2]<.078 and t-self.lastRise>.155 and t>.08):
                self.lastRise=t;self.up=len(self.history)
        self.history.append((t,x));self.found+=1
        if self.up is None:
            hh=self.history[-6:]
        else:
            hh=self.history[max(self.up,len(self.history)-18):]
        if len(hh)<4:return
        u=np.array([w[0] for w in hh])-t;z=np.stack([w[1] for w in hh])
        b=u-u.mean();k=b/(b@b)
        # Estimate time above the plane and lateral motion, using only RGB-derived observations.
        h=z[:,2]-.020+.5*G*u*u
        vz=k@h;h0=h.mean()-vz*u.mean()
        w=np.sqrt(max(0,vz*vz+2*G*h0))
        end=t+(vz+w)/G;begin=t+(vz-w)/G
        if self.up is not None and .035<t-self.lastRise<.16 and 1.<w<3.45 and abs(begin-self.lastRise)<.055:
            T=2*w/G;V=(np.sqrt(2*G*self.height)-self.ec*w)/1.93
            V=clip(V,.012,self.amax*T*.25)
            self.start=begin;self.end=end;self.T=T;self.V=V
            if len(hh)==4:self.pred.append([now,t,begin,end,w,V])
        vel=k@z[:,:2];at=z[:,:2].mean(0)-vel*u.mean()
        if np.linalg.norm(vel)<.35:
            self.vxy=vel;self.xy=at;self.txy=t
    def policy(self,o):
        now=o['time']
        if o['image'] is not None:
            t=now-o['image_age']
            if t>self.last+.0001:
                self.last=t
                a=detect(o['image']) if o['image'].ndim>1 else o['image']
                self.take(t,position(*directions(o['q_image']),a,self.cal)[0],now)
        c=SimpleNamespace(frames=ctrl.poses(ctrl.target(o['q'],o['gripper_width'])))
        d=tool(c)-P
        end=self.end
        phi=(now+DT-end+self.phase)/self.T
        f,g=triangular(phi)
        vz=self.amp*self.V*f+4.0*(self.V*self.T*g-d[2])
        if now<.142:vz=min(.175,(now+.008-.031)*1.84)
        xy=self.xy+np.clip(now-self.txy+.065,.08,.34)*self.vxy
        speed=np.clip((xy*.84-d[:2])*6+.28*self.vxy,-.19,.19)
        self.tilt=np.clip(-self.kp*xy-self.kv*self.vxy,-.066,.066)
        self.logs.append([now,self.end,self.V,vz,d[2],self.last,self.txy,*self.vxy])
        return track(c,o,speed,vz,self.tilt),.0285
