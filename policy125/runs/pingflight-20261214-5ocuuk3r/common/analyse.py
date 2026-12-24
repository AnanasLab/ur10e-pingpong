"""Recompute the target score and independently reconstruct all transport events. Needs NumPy."""
import csv,sys
from pathlib import Path
import numpy as np
from channel import jitter
GROUPS=['raw25','target25','raw45','target45','jitter','ordered','both','orderedboth','skew','shifted']
CLEAR=['raw25','target25','target45','jitter','ordered','orderedboth']
def rows(path,items):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-9)
def quantile(vals,q=.5):
    return round(float(np.quantile(vals,q)),4) if len(vals) else ''
def newest(source,read):
    # Independent reference, sorted by delivery time, then take the newest source index.
    order=source[:,1].argsort()
    i=np.searchsorted(source[order,1],read,side='right')
    return np.r_[-1,np.maximum.accumulate(order)][i]
def check(d,group,j,local,trial):
    mat,cam,cmd,est,jc,ju=d['settings']
    sweep=group in ('fixed','random')
    ordered=sweep or group in ('ordered','orderedboth','shifted')
    assert int(d['trial_id'])==j and bool(d['local'])==local and not d['rest']
    assert bool(d.get('batch',False))==ordered
    assert mat==(45 if group.endswith('45') else 25) and str(d['mode'])==('old' if group.startswith('raw') else 'new')
    if sweep:
        from design import schedules
        camera,command,dc,du=schedules(j,group)
        assert str(d['condition'])==group
        same(d['initial'],trial)
        same(d['settings'],[25,dc,du,70,25 if group=='random' else 0,8 if group=='random' else 0])
    else:
        assert cam==70 and cmd==(78 if group in ('skew','shifted') else 70) and est==(78 if group=='shifted' else 70)
        assert jc==(25 if group in ('jitter','ordered','both','orderedboth') else 0)
        assert ju==(8 if group in ('both','orderedboth') else 0)
    a=d['a'];u=d['issued'];m=d['applied'];e=d['exposures'];tm=d['telemetry']
    ca=d['cam_arrival'];ua=d['cmd_arrival'];obs=d['obs']
    same(a[0,1:7],trial[4:10]);same(a[:,0],np.arange(len(a))*.008)
    timeout=str(d['stop'])=='time'
    assert len(a)==len(u)+1-int(timeout)
    # Timeout ends immediately after the final step. Only pre-step truth exists for that tick.
    same(u[:,0],m[:,0]+2);same(m[:,0],a[:len(m),0]*1000);same(tm[:,0],u[:,0])
    same(e[:,0],np.ceil(np.arange(1,len(e)+1)*125/60)*8-4)
    same(tm[:len(a)-1,1:7],a[:-1,13:19]+.002*a[1:,19:25]);same(tm[:len(a)-1,7:],a[1:,19:25])
    k=e[:,0].astype(int)//8
    same(e[:,1:],a[k,13:19]+.004*tm[k,7:])
    for link,expected,delay,spread,seed in [(ca,e,cam,jc,2*j),(ua,u,cmd,ju,2*j+1)]:
        rng=(camera if link is ca else command) if sweep else jitter(delay,spread,seed)
        same(link[:,0],expected[:,0])
        same(link[:,1]-link[:,0],[rng(i,t) for i,t in enumerate(link[:,0])])
    idx=newest(ua,m[:,0]);has=idx>=0
    same(m[has,1:],u[idx[has]]);assert np.all(m[~has,1:3]==-1)
    if not ordered:
        ids=newest(ca,u[:,0]);same(u[:,1],np.where(ids>=0,ca[ids,0],-1))
        active=(u[:,1]>=0)&(np.diff(u[:,1],prepend=-1)>0)
        use=u[active,:2]
    else:
        use=d['consumed']*1000
        assert np.all(np.diff(use[:,1])>0) and np.all(np.diff(use[:,0])>=0)
        ix=np.searchsorted(use[:,0].round(5),u[:,0],side='right')
        same(u[:,1],np.r_[-1,use[:,1]][ix])
    if 'consumed' in d and len(d['consumed']):same(use,d['consumed']*1000)
    ids=np.searchsorted(ca[:,0],use[:,1].round(5))
    same(ca[ids,0],use[:,1]);assert np.all(ca[ids,1]<=use[:,0]+1e-8)
    assert int(d['seen'])==len(use)
    assert set(np.rint(obs.reshape(-1,4)[:,0]*1000))<=set(use[:,1].round(5))
    ages=use[:,0]-use[:,1]
    arrival=(ca[:,1]<=u[-1,0]).sum()
    changes=has&(np.diff(m[:,1],prepend=-1)>0)
    delays=m[changes,0]-m[changes,1]
    valid=(m[:,2]>=0)&(np.diff(m[:,2],prepend=-1)>0)
    combined=m[valid,0]-m[valid,2]
    if jc==0:same(ages,np.full(len(ages),cam))
    if ju==0:same(delays,np.full(len(delays),cmd))
    if jc==0 and ju==0:same(combined,np.full(len(combined),cam+cmd))
    fq=d['forecast_q'];qerr=''
    if len(fq):
        shift=round((est+2)/8)
        same(fq[:,0]*1000,u[:,0]+est)
        qerr=np.max(abs(fq[:-shift,1:7]-a[shift:len(fq),13:19]))
        if ju==0 and est==cmd:same(fq[:-shift,1:],a[shift:len(fq),13:25])
    events=d['events'];n=len(events);t=events[:,0];h=d['h']
    same(t/.002,np.rint(t/.002));assert (np.diff(t)>.074999).all()
    same(h,[a[(a[:,0]>=s)&(a[:,0]<v),3].max()-.020-a[round(s/.008),9] for s,v in zip(t,t[1:])])
    full=n==20;assert full==(str(d['stop'])=='goal')
    last=h[-5:]*100 if full else []
    ok=full and np.all((25<=last)&(last<=35))
    r=dict(group=group,id=j,hits=n,stop=str(d['stop']),target=int(ok),last5_median_cm=quantile(last),
           last5_min_cm=quantile(last,0),last5_max_cm=quantile(last,1),frames_arrived=arrival,
           used=len(use),detected=len(obs),applied=changes.sum(),cam_ms=quantile(ages),command_ms=quantile(delays),
           first_effect_ms=quantile(combined),max_q_err_rad=qerr,blocked=int(a[:,28].sum()),
           stroke_first_500ms_mm=round(np.ptp(a[a[:,0]<=.5,9])*1000,3))
    return r,dict(last=last,ages=ages,delays=delays,combined=combined,cost=d['cost_ms'])
