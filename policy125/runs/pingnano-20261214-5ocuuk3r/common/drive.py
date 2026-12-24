from task import *
def inverse_approach(obs,vel):
    speed=np.max(abs(vel));n=max(1,int(np.ceil(speed/(2*DT))))
    distance=n*DT*(speed-(n-1)*DT)
    return obs['q']+vel*(distance/max(1e-13,speed))
def jac(c):
    J=ctrl.jac(c.frames).copy()
    J[:3]+=np.cross(J[3:].T,tool(c)-c.frames['tcp'][:3,3]).T
    return J
def rhythm(j,amp=1.46):
    # 32 samples per period, ramp up the first half cycle from rest.
    t=j%32
    return DT*amp*((-j if j<=4 else j-8) if j<16 else 24-t if t>=16 else t-8)
def issue(c,obs,j,amp=1.46,tilt=np.zeros(2),xy=None):
    velocity=obs['dq']
    J=jac(c)
    v0=J@velocity
    a=tool(c)-P
    n=-c.frames['tool0'][:3,1]
    correction=np.array([n[0],n[1]])-tilt
    # Keep the vertical rhythm. Fit the two requested angular corrections within arm acceleration limits.
    cmd=np.r_[-8*a[:2],rhythm(j,amp),v0[3:5],0.]
    if xy is not None:
        cmd[:2]=v0[:2]+np.clip(xy-v0[:2],-.85*DT,.85*DT)
    acc=np.clip(11**2*correction[::-1]*[1,-1]-v0[3:5]*16,-1.8,1.8)
    inv=np.linalg.inv(J); base=inv@cmd;dv=inv[:,3:5]@(acc*DT)
    m=2.99*DT
    bounds=np.where(dv>=0,velocity+m-base,velocity-m-base)
    good=abs(dv)>1.e-10
    mult=np.clip(np.min(bounds[good]/dv[good]),0.,1.) if np.any(good) else 1.
    return inverse_approach(obs,base+mult*dv)
def rollout(task,xyz,vel,amp=1.46,steps=76,feedback=None):
    e=task.e;c=e.controller
    obs=task.reset(xyz,vel)
    rows=[];target=np.zeros(2)
    for j in range(steps+1):
        t=DT*j;f,R=task.face();x,v=read(e,'ball')
        rows.append(np.r_[t,x-P,v[:3],f-P,R[:,2],obs['q'],obs['dq'],tool(c)-f,float(c.blocked),float(e.scene.pinched)])
        if j==steps:break
        if feedback:target=feedback(obs)
        obs=e.step(issue(c,obs,j+1,amp,target),task.width)
    return np.array(rows)
def impacts(a):
    s=np.sum((a[:,1:4]-a[:,7:10])*a[:,10:13],axis=1)-.02
    i=np.flatnonzero((s[1:]<=0)&(s[:-1]>0))
    return i
def graph(a):
    i=impacts(a)
    print('events',len(i),i[:9],'peaks',[round(1e3*a[j:k,3].max()-20,1) for j,k in zip(i[:7],i[1:8])], 'amp mm',np.round([a[:,9].min()*1e3,a[:,9].max()*1e3],2),'pad error mm',np.max(abs(a[:,25:28]))*1e3,'blocked',a[:,28].sum(),'held',a[1:,29].mean(),flush=True)
if __name__=='__main__':
    for rigid in [False,True]:
        with Task(rigid,width=.0285) as task:
            for amp in [0,1.45]:
                start=time.time();a=rollout(task,[0,0,.106],[0]*6,amp,steps=250)
                print(rigid,amp,round(time.time()-start,2),task.e.contact_events[:6]);graph(a)
