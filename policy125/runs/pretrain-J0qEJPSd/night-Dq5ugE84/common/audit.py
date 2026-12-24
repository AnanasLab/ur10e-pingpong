"""Re-score both arms from saved states. No physics truth is used inside the policy."""
import sys
from pathlib import Path
import numpy as np
from design import N,release
from analyse import check,rows,same,quantile
from channel import jitter
from design import SEED

# Frozen geometry & clocks of the scored scene. This allows a NumPy-only audit.
# The simulation imports the actual rig and recomputes everything from its own assets.
RIM=.068792902
Z0=.16
RADIUS=.080
NAMES=('wrist','left','right')
def side_schedule(i,j):
    phase=(int(np.random.default_rng([SEED,i,55]).integers(4))+2*(j-1))%4
    center=np.random.default_rng([SEED,i,66,j]).uniform(-15,15)+(67.3 if j==1 else 80.5)
    return phase,jitter(center,25,[SEED,i,77,j])
def stats(group,i,d):
    r,z=check(d,'random',i,False,release(i))
    r['group']=group
    a=d['a'];u=d['issued'];e=d['exposures'];t=d['events'][:,0]
    lower=Z0+a[:,9]-RIM-.012*abs(a[:,12])-RADIUS*np.linalg.norm(a[:,10:12],axis=1)
    r['blade_lower_bound_mm']=round(1000*lower.min(),3)
    r['unpinched_ticks']=int(sum(a[1:,29]==0))
    z['offset']=d['offset']*1000
    z['interval']=np.diff(t)[-5:]
    z['vyerr']=[]
    # Evaluate lateral velocity at the last decision by 200 ms after a high bounce.
    for j,(start,end) in enumerate(zip(t,t[1:])):
        if d['h'][j]<.25 or start+.2>=end:continue
        l=d['logs'][np.searchsorted(d['logs'][:,0],start+.2,side='right')-1]
        z['vyerr'].append(abs(l[8]-np.interp(l[0],a[:,0],a[:,5]))*1000)
    r.update(left=0,right=0,fit_ticks=0,raw_y_mm='',refined_y_mm='')
    if group=='three':
        mat=d['matched'];fit=d['fits']
        stamps=mat[:,1]*1000
        assert len(np.unique(stamps))==len(stamps)
        assert set(mat[:,2])=={1,2}
        for j,key in enumerate(NAMES[1:],1):
            phase,delay=side_schedule(i,j)
            s=d[key];same(s[:,0],e[phase::4,0])
            same(s[:,1]-s[:,0],[delay(k,v) for k,v in enumerate(s[:,0])])
            idx=mat[:,2]==j
            k=np.searchsorted(s[:,0],np.rint(stamps[idx]))
            same(s[k,0],stamps[idx])
            assert np.all(s[k,1]<=mat[idx,0]*1000+1e-7)
            r[key]=int(idx.sum())
        ob=d['obs'];same(ob[np.searchsorted(ob[:,0],mat[:,1])],mat[:,[1,3,4,5]])
        use=d['consumed'];k=np.searchsorted(use[:,1],mat[:,1])
        same(use[k,1],mat[:,1]);assert (use[k,0]<=mat[:,0]+1e-9).all()
        assert min(fit[:,4])>=2 and fit[0,0]>=mat[1,0]
        logged=d['logs'];idx=np.searchsorted(logged[:,0],fit[:,0]);same(logged[idx,0],fit[:,0]);same(logged[idx,8],fit[:,3])
        r['fit_ticks']=len(fit)
        yt=np.interp(mat[:,1],a[:,0],a[:,2])
        for key,j in [('raw_y_mm',4),('refined_y_mm',7)]:
            z[key]=1000*abs(mat[:,j]-yt);r[key]=quantile(z[key])
        z['match_age']=(mat[:,0]-mat[:,1])*1000
    return r,z

def roll_stats():
    out=[]
    for j in (1,-1):
        v=np.loadtxt(f'flip{j}.csv',skiprows=1,delimiter=',')
        assert np.all(v[:,5]==1) and not v[:,6].any() and v[:,4].min()>0 and v[-1,2]==0
        assert abs(v[:,2]).max()<=.75+1e-8
        same(v[:,0],np.arange(1,len(v)+1)*.008)
        same(np.sum(v[:,2])*.008,j*np.pi)
        out.append(dict(direction=j,settled_s=round(v[-1,0],3),including_70ms_s=round(v[-1,0]+.070,3),
            angle_deg=round(v[-1,3],4),angle_at_496ms_deg=round(v[61,3],3),
            nearest_90deg_s=v[abs(v[:,3]-90).argmin(),0],first_179deg_s=v[v[:,3]>=179,0][0],
            min_gap_mm=round(v[:,4].min()*1000,3),closest_s=v[v[:,4].argmin(),0],
            max_speed_rad_s=round(abs(v[:,2]).max(),3)))
    rows('turns.csv',out)
    print('rim',RIM,'zero delta',Z0-RIM,'sum joint bounds rad/s',6*.75)
def main():
    roll_stats()
    results=[];episodes=[]
    for group in ('mono','three'):
        per=[];extra=[]
        for i in range(N):
            with np.load(Path(group)/f'{i}.npz') as f:d=dict(f)
            r,z=stats(group,i,d)
            per.append(r);extra.append(z)
            if group=='three':
                with np.load(f'mono/{i}.npz') as m:
                    for key in ('initial','settings','cam_arrival','cmd_arrival'):
                        n=min(len(m[key]),len(d[key]));same(m[key][:n],d[key][:n])
        episodes+=per
        get=lambda key:np.array([r[key] for r in per])
        allv=lambda key:np.concatenate([v[key] for v in extra])
        q=lambda key,p=.5:quantile(allv(key),p)
        out=dict(group=group,n=N,full20=sum(get('hits')==20),target=sum(get('target')),
          last5_median_cm=q('last'),last5_median_flight_s=q('interval'),last5_max_flight_s=q('interval',1),
          blocks=sum(get('blocked')),pinch_loss=sum(get('unpinched_ticks')),blade_lower_bound_mm=min(get('blade_lower_bound_mm')),
          wrist_ms=q('ages'),cmd_ms=q('delays'),frame_to_applied_ms=q('combined'),frame_to_applied_p95=q('combined',.95),
          left=sum(get('left')),right=sum(get('right')),ticks_using_stereo=sum(get('fit_ticks')),
          vy_n=len(allv('vyerr')),vy_abs_median_mm_s=q('vyerr'),vy_abs_p95_mm_s=q('vyerr',.95),
          offset_median_mm=q('offset'),offset_p95_mm=q('offset',.95),
          cost_p95_ms=q('cost',.95),over_8ms_pct=round(np.mean(allv('cost')>8)*100,3))
        for key in ('raw_y_mm','refined_y_mm','match_age'):
            for lab,p in [('median',.5),('p95',.95)]:out[key+'_'+lab]=q(key,p) if group=='three' else ''
        results.append(out)
        print(out,flush=True)
    pairs=[dict(id=i,mono=r['target'],three=s['target'],change=s['target']-r['target'],
          mono_min=r['last5_min_cm'],mono_max=r['last5_max_cm'],three_min=s['last5_min_cm'],three_max=s['last5_max_cm'])
          for i,(r,s) in enumerate(zip(episodes[:N],episodes[N:]))]
    print('changed',[(k['id'],k['change']) for k in pairs if k['change']])
    rows('paired.csv',pairs);rows('episodes.csv',episodes);rows('summary.csv',results)
if __name__=='__main__':main()
