"""Passive replay of launch logic. No hardware, network, or motion commands."""
from pathlib import Path
import json, numpy as np, torch as t
from camera import Cameras, estimate
from entry_gate import bootstrap
t.set_num_threads(2)
path=Path('../PingStand/drop01')
cam=Cameras('cpu')
ticks=[np.load(path/f'time{i}.npy')[:,0] for i in range(3)]
zero=ticks[0][0]
events=[]
for j,(ox,oy,size) in enumerate([(92,0,240),(64,0,320),(266,0,320)]):
    b=np.load(path/f'box{j}.npy')[:,0]
    good=(b[:,4]>=.25)&((b[:,:2]-b[:,2:4]/2).min(1)>1.5)&((b[:,:2]+b[:,2:4]/2).max(1)<size-1.5)
    for idx in np.flatnonzero(good):
        events.append((ticks[j][idx]-zero,j,idx,b[idx,:2]+np.array([ox-.5,oy-.5])))
events.sort(key=lambda x:x[0])
def pairs(lag,gap):
    # Try all pairs already received, oldest accepted observations cannot be reused.
    pending=[]; candidates=[]
    for i,(tm,j,idx,uv) in enumerate(events):
        pending=[k for k in pending if tm-events[k][0]<=gap+max(lag)-min(lag)]
        for k in pending:
            tt,j2,idx2,xy=events[k]
            if j2==j:continue
            skew=abs((tm-lag[j])-(tt-lag[j2]))
            if skew<=gap:candidates.append((i,skew,k))
        pending.append(i)
    candidates.sort()
    N=len(candidates)
    uv=t.zeros(N,3,2);vis=t.zeros(N,3,dtype=t.bool);ts=t.zeros(N,3)
    for row,(i,skew,k) in enumerate(candidates):
        for e in [i,k]:
            tm,j,idx,xy=events[e]
            uv[row,j]=t.as_tensor(xy)
            vis[row,j]=True
            ts[row,j]=float(tm)
    tri=cam.pair(uv,vis,cam.T[None,:,:3].expand(N,-1,-1,-1),ts-t.tensor(lag),ts).numpy()
    used=set(); packets=[]
    for (i,skew,k),row in zip(candidates,tri):
        if np.isfinite(row[-1]) and i not in used and k not in used:
            used.update([i,k]); packets.append(row)
    return np.array(packets)

def gate(packets,extra,phase):
    # Evaluate readiness on every tick as if still waiting for the first bounce.
    # One appearance of a launch condition is enough to trigger.
    now=np.arange(phase,55.,.016)
    use=np.searchsorted(packets[:,4]+extra,now,'right')[:,None]-1-np.arange(26)
    h=packets[use.clip(min=0)].copy()
    h[:,:,4]+=extra
    h[use<0,4]=np.inf
    result,launch,_=bootstrap(t.tensor(h),t.tensor(now[:,None],dtype=t.float32),t.zeros((len(now),1),dtype=t.bool),'up')
    ready=now[launch.numpy()[:,0]]
    triggers=ready[np.diff(ready,prepend=-10)>1.5]
    # Inspect each forecast at the last tick at least 100 ms before the fitted
    # next impact. Mask samples from the descent as the production gate does.
    check=[]
    for time in triggers:
        k=int(np.argmin(abs(first-time)))
        if k not in (1,2,3) or abs(time-first[k])>.35:continue
        row=now.searchsorted(time)
        stop=now.searchsorted(second[k]-.1,side="right")-1
        if stop<row:continue
        segment=h[row:stop+1].copy()
        cutoff=np.sort(segment[0,:,3][np.isfinite(segment[0,:,4])])[-3]
        segment[:,:,4][segment[:,:,3]<cutoff]=np.inf
        tick=now[row:stop+1]
        ok,_,_,xy,eta,_,_=estimate(t.tensor(segment),t.tensor(tick[:,None],dtype=t.float32))
        assert ok[0,0]
        i=np.flatnonzero(ok.numpy()[:,0])[-1]
        point=xy[i].numpy()*1000
        check.append(dict(drop=k+1,t_before_ms=float((second[k]-tick[i])*1000),
            xy_mm=point.tolist(),error_mm=float(np.linalg.norm(point-targets[k-1])),
            dt_ms=float((tick[i]+float(eta[i,0])-second[k])*1000)))
    return ready,triggers,check
# Ground truth is used only after evaluating the entire 55s timeline. Times from the
# prior fit refer to packet arrival, with 70ms assumed to translate to physical time.
impacts=[row['fit']['time']-.070 for row in json.loads((path/'impacts.json').read_text())]
first=np.array(impacts[:5])
# First and last trials have no fitted second contact. Use approximate windows only for scoring the start.
second=np.array([first[0]+.165,*impacts[5:8],first[4]+.435])
targets=np.array([r['fit']['point_mm'][:2] for r in json.loads((path/'impacts.json').read_text())[5:8]])
out=[]
for name,lag,gap in [('equal',[.07]*3,.00833),('nominal',[.070,.0673,.0805],.00833),('tight',[.07]*3,.005)]:
    packets=pairs(lag,gap)
    for extra in (.0,.016):
        trials=[]
        for phase in np.arange(0,.016,.001):
            ready,triggers,check=gate(packets,extra,phase)
            first_ready=[float(r[0]) if len(r) else None for a,b in zip(first,second) for r in [ready[(ready>a)&(ready<b)]]]
            outside=ready[(np.abs(ready[:,None]-first[None,:])>1.50).all(1)]
            trials.append(dict(autonomous_s=triggers.tolist(),check=check,phase_ms=round(phase*1000),ready_s=ready.tolist(),after_bounce_s=first_ready,outside_s=outside.tolist()))
        print(name,extra,'pairs',len(packets),'outside',sum(bool(row['outside_s']) for row in trials))
        for j in range(5):
            r=np.array([tr['after_bounce_s'][j] for tr in trials if tr['after_bounce_s'][j] is not None])
            print(j+1,len(r), 'ahead ms',np.round((second[j]-np.quantile(r,[1,.5,0]))*1000) if len(r) else '-')
        print('phase0', np.round(trials[0]['ready_s'],3)[:32])
        out.append(dict(mode=name,lag_s=lag,max_skew_s=gap,extra_s=extra,first_s=first.tolist(),return_s=[None,*second[1:4],None],window_end_s=second.tolist(),trials=trials))
Path('replay_start.json').write_text(json.dumps(out,indent=2))
