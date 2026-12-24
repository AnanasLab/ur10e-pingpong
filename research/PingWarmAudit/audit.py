"""Offline replay for PingWarm. Event taps have no input to policy, vision or physics."""
from pathlib import Path
import torch as t, numpy as np, csv,sys
import check_control as cc
from stroke import WIDTH,LAGS
from pose import target,errors
t.set_num_threads(2)
ref=dict(np.load('held.npz')); cfg=dict(np.load('inputs.npz')); data=dict(np.load('matched.npz'))
assert np.array_equal(cfg['ids'],ref['ids'])
failed=np.flatnonzero(ref['count']<10)
folder=Path('runs');folder.mkdir(exist_ok=True)
def truth(ids):return np.stack([target(g) for g in data['grip'][ids]])
@t.inference_mode()
def run(name,ids,seed=750015,tweak=None,log=False):
    n=len(ids)
    model=cc.build('cpu')
    guess=cfg['guess'][ids].copy()
    start=np.rint(ref['release'][ids]/.016).astype(int)
    if tweak=='oracle':guess=truth(ids)
    e=cc.begin(ids,guess,'cpu',data)
    e.obs.zero_()
    e.body[:,2]=t.tensor(ref['height'][ids])
    e.hold_until=t.tensor(start)[:,None]
    if callable(tweak):tweak(e,ids)
    t.manual_seed(seed)
    hist=t.zeros(n,max(LAGS)+1,WIDTH);lags=t.tensor(LAGS)
    active=t.ones(n,dtype=t.bool);count=t.zeros(n);band=t.zeros(n)
    why=t.zeros(n,dtype=t.int32);events=[]
    def probe(crossing,reason,at,pt,rho,off,prior,flight,peak,vin,vout,rel,normal,q,plan,track):
        mask=active&(reason[:,0]!=0)&(why==0)
        why[mask]=reason[mask,0]
        if log:
            m=active&(crossing[:,0]|mask)
            if not m.any():return
            def xy(x):return x[:,:2].norm(dim=1,keepdim=True)
            cols=t.cat([at,reason,rho*1e3,off*1e3,flight,peak,xy(pt)*1e3,xy(q)*1e3,vin,vout,rel,normal,(plan[:,0:1]-at)*1e3,track[:,-1:]],1)
            for j,row in zip(m.nonzero().flatten().tolist(),cols[m].tolist()):
                events.append([int(ref['ids'][ids[j]]),*row])
    e.probe=probe
    for step in range(625):
        act=model(hist.index_select(1,lags).flatten(1))[:,:6]
        obs,_,done,hit,h,_=e.step(act)
        hist=t.cat([obs[:,None],hist[:,:-1]],1)
        hit=(hit[:,0]>0)&active
        count+=hit;band+=hit&(count>5)&(abs(h[:,0]-.30)<=.05)
        active&=(done[:,0]<.5)&(count<10)
        if step%10==9 and not active.any():break
    if log:
        with open(folder/(name+'.csv'),'w',newline='') as f:
            w=csv.writer(f);w.writerow('id t flags rho_mm dx_mm dy_mm dz_mm dt_s peak_m ball_xy_mm pad_xy_mm in_x in_y in_z out_x out_y out_z pad_vx pad_vy pad_vz nx ny nz plan_delta_ms track'.split());w.writerows(events)
    np.savez_compressed(folder/(name+'.npz'),ids=ref['ids'][ids],count=count.numpy(),band=band.numpy(),why=why.numpy())
    return count.numpy(),why.numpy()
def initial():
    base,why=run('base',np.arange(400),log=True)
    np.testing.assert_array_equal(base,ref['count'])
    np.testing.assert_array_equal(np.load('runs/base.npz')['band'],ref['band'])
    print('verified',ref['ids'][failed],base[failed],why[failed],flush=True)
    rows=[row for row in csv.DictReader(open('runs/base.csv')) if int(row['id']) in ref['ids'][failed]]
    for r in rows:
        if int(float(r['flags'])):print(r['id'],*[round(float(r[k]),3) for k in ['rho_mm','dt_s','peak_m','ball_xy_mm','pad_xy_mm','in_x','in_y','in_z','plan_delta_ms']],flush=True)
    a,b=run('repeat',np.repeat(failed,100),4605103)
    print('success rates', (a.reshape(-1,100)==10).sum(1),'causes',np.unique(b,return_counts=True),flush=True)
if __name__=='__main__':initial()
