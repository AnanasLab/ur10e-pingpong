"""Local counterfactual on saved targets, through the unchanged Sorbonne geometry and measured filter."""
from field import *
from sorbonne_control.control import ACC
from adapter import Planner,reference,DT
from profiles.matrix import profiles
from within.matrix import profiles as within
W=np.asarray(json.loads(Path('lab/drive.json').read_text())['weights'])
actual=json.loads(Path('contacts.json').read_text())
def target(c,cmd,scale):
    if scale==1:return reference(c,cmd)
    _,R,J=blade(c.frames)
    v=J@c.v[:6]
    dv=np.clip(cmd[:3]-v[:3],[-.0068,-.0068,-.0384],[.0068,.0068,.0384])
    a=np.clip(121*(-R[:2,1]-cmd[3:])[::-1]*[1,-1]-16*v[3:5],-1.8,1.8)
    u=np.linalg.solve(J,np.r_[v[:3]+dv,v[3:5]+DT*a,0.])
    u/=max(1.,np.max(abs(u))/(scale*.14),np.linalg.norm(u)/(scale*.24))
    ticks=np.clip(np.ceil(max(abs(u))/(2*DT)),1,100)
    factor=ticks*DT*(1-(ticks-1)*DT/max(max(abs(u)),1e-12))
    return np.r_[c.x[:6]+u*factor,c.x[6]]
def analyze(k,r,ref,scale,acc):
    first=actual[k][1]
    t=first['t']
    idx=np.where(r.t<t+.045)[0]
    state=feedback(r.log[0]['q'],181)
    pl=Planner()
    old=ACC.copy()
    try:
        ACC[:6]=acc
        pl.g.tcp_limit=ref
        pl.reset(state)
        c=pl.controller
        hist=np.tile(state,(len(W),1))
        before=state
        times=[];errors=[];data=[]
        for i in idx:
            if r.log[i]['command'] is None:continue
            c.step(target(c,r.cmd[i],scale))
            if c.why:raise RuntimeError(str(c.why))
            q=W@hist
            hist[1:]=hist[:-1].copy()
            hist[0]=c.x
            dq=(q[:6]-before[:6])/DT
            before=q
            p,R,J=blade(poses(q))
            vel=J@dq
            normalspeed=(vel[:3]+np.cross(vel[3:],first['p']-p))@(-R[:,1])
            data.append([normalspeed,max(abs(dq)),np.linalg.norm(c.v[:6])*DT,max(abs(c.x[:6]-q[:6])),max(abs(c.x[:6]-Q)),np.linalg.norm(c.x[:6]-q[:6]),blade(c.frames)[2][2]@c.v[:6]])
            errors.append(max(abs(c.x[:6]-r.log[i]['goal'])))
            times.append(r.t[i])
        d=np.array(data)
        if ref==.08 and acc==3 and scale==1:assert max(errors)<1e-7,max(errors)
        return dict(hit_up=float(np.interp(t,times,d[:,0])),peak_up=float(d[:,0].max()),max_dq=d[:,1].max(),jump=d[:,2].max(),tracking=d[:,3].max(),excursion=d[:,4].max(),l2=d[:,5].max(),peak_goal=d[:,6].max())
    finally:
        ACC[:]=old
        pl.close()
if __name__=='__main__':
    runs=[Run(p) for p in paths[1:]]
    result={}
    for name,ref,scale,acc in profiles[:-1]+within[1:-1]:
        try:
            records=[analyze(i,r,ref,scale,acc) for i,r in enumerate(runs)]
        except RuntimeError as e:
            print(name,e);continue
        result[name]=records
        print(name, *(np.round([j[k]*1000 for j in records]).astype(int) for k in ['hit_up','peak_goal']))
    Path('first_impact.json').write_text(json.dumps(result,indent=2))
