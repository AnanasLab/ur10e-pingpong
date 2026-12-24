"""Paired RGB and noise-only observation replay on held-out native drops."""

import torch as t, numpy as np, json
from camera import Cameras, estimate


import sys, csv

def evaluate(label):
    t.set_num_threads(1)
    t.manual_seed(731024)
    data = np.load(label+".npz")
    load = lambda k: t.from_numpy(data[k]).float()
    n = 256
    h = 16
    B = n * h
    c = Cameras("cpu")
    pos = load("xyz")
    vel = load("v")
    T = load("T")[..., :3, :].clone()
    T[..., 3] -= t.tensor([0.1, -1.03, 0.16])
    now = load("t").view(-1, 1)
    assert t.allclose(now[:16].flatten(), t.arange(2, 18) * 0.016)
    uv, vis = c.project(pos, T)
    b = load("yolo")
    real = b[:, :, 2] >= 0.25
    print("boxes real and simulated FOV", real.sum(0), vis.sum(0))
    offset = (b[:, :, :2] - uv)[real & vis]
    print("pixel residual median", offset.norm(dim=1).median().item())
    assert offset.norm(dim=1).median().item() < 1.5

    def episode(cols):
        return t.rand(n, cols).repeat_interleave(h, 0)

    def gauss():
        return t.randn(n, 3, 2).repeat_interleave(h, 0)

    delivery = now + c.delay + 0.00946558 + 0.03 * (episode(3) - 0.5) + 0.05 * (t.rand(B, 3) - 0.5)
    stamp = now + t.randn(n, 3).repeat_interleave(h, 0) * 0.0015 + t.randn(B, 3) * 0.0005
    shift = gauss() * 0.45 + t.randn(B, 3, 2) * 0.25
    keep = t.rand(B, 3) > 0.025
    # Raw XYZ with the same latency budget, no visibility mask.
    raw = t.cat(
        [pos + t.randn_like(pos) * 0.002, stamp.mean(1, True), delivery.median(1, True).values], 1
    )
    streams = {
        "RGB": c.pair(b[:, :, :2] - c.bias + shift, real & keep, T, stamp, delivery),
        "projection": c.pair(
            uv + c.sigma * t.randn(B, 3, 2) + shift, vis & keep, T, stamp, delivery
        ),
        "xyz2mm": raw,
    }
    if label=='low':
        np.savez_compressed('delivered.npz', T=T.numpy(), ts=stamp.numpy(), receipt=delivery.numpy(),
            xy=(b[:,:,:2]+shift).numpy(), ok=(real&keep).numpy(), seed=data['seed'])
    def gated(mask):
        a=raw.clone()
        a[mask.sum(1)<2,4]=100.
        return a
    streams.update(xyzFOV=gated(vis),xyzDetect=gated(real),xyzDetectKeep=gated(real & keep))
    pair=streams['RGB']
    streams['xyzPairTime']=t.cat((raw[:,:3], pair[:,3:]),1)
    streams['RGB_no_extra']=c.pair(b[:,:,:2]-c.bias,real,T,now.expand(-1,3),delivery)
    streams['RGB_half_latency']=c.pair(b[:,:,:2]-c.bias+shift,real&keep,T,stamp,now+0.5*(delivery-now))
    streams['RGB_no_latency']=c.pair(b[:,:,:2]-c.bias+shift,real&keep,T,stamp,now.expand(-1,3))
    p=pos[::h]; u=vel[::h]
    z0=t.tensor([np.random.default_rng([874,int(seed)]).uniform(.30,.50) for seed in data['seed'][::h]])
    assert (z0-p[:,2]+u[:,2]*.032+4.905*.032**2).abs().max()<.0006
    impact=.032+(u[:,2]+(u[:,2]**2+19.62*(p[:,2]-.020)).sqrt())/9.81
    xy0=p[:,:2]+u[:,:2]*(impact[:,None]-.032)
    deadline=(impact-.070)
    deadline_grid=(deadline/.016).floor()*.016
    valid_detector=(real&keep).sum(1)>=2
    def counts(a):
        return a.reshape(n,h).sum(1)
    before=now[:,0] <= deadline_grid.repeat_interleave(h)
    pair_times=pair[:,4].reshape(n,h)
    enough_in_frame=counts(before&valid_detector)>=3
    enough_arrived=(pair_times<=deadline_grid[:,None]).sum(1)>=3
    modes={}; all_results={}
    for name,s in streams.items():
        first=t.full((n,),float('inf')); last=t.zeros_like(first)
        xyerr=t.full((n,),float('nan')); terr=xyerr.clone()
        for step in range(5,17):
            when=t.full((n,1),.016*step)
            ok,_,_,xy,eta,_,_=estimate(s.reshape(n,h,5),when)
            idx=ok[:,0] & (impact >= when[:,0]+.070)
            first[idx]=t.minimum(first[idx],when[idx,0])
            last[idx]=when[idx,0]
            xyerr[idx]=(xy[idx]-xy0[idx]).norm(dim=1)*1000
            terr[idx]=(when[idx,0]+eta[idx,0]-impact[idx]).abs()*1000
        ok=last>0
        q=lambda x:[round(float(x[ok].quantile(p)),3) for p in (.5,.95)] if ok.any() else []
        modes[name]=dict(ready=int(ok.sum()),xy_mm_med_p95=q(xyerr),time_ms_med_p95=q(terr),
            slack_ms_med_p95=q(1000*(deadline-first)),both15=int(((xyerr<=15)&(terr<=15)&ok).sum()),
            groups=[int((ok&(z0>=lo)&(z0<hi)).sum()) for lo,hi in [(.3,.35),(.35,.4),(.4,.45),(.45,.50)]])
        all_results[name]=ok
    ok=all_results['RGB']
    assert not (ok&~enough_arrived).any()
    reason=dict(not_in_view_or_dropout=int((~enough_in_frame).sum()),
        late_or_invalid_pair=int((enough_in_frame&~enough_arrived).sum()),
        fit_rejected=int((enough_arrived&~ok).sum()),ok=int(ok.sum()))
    disagreement={k:int((v^ok).sum()) for k,v in all_results.items()}
    out=dict(input=label,n=n,seed=data['seed'][::h].tolist(),bins=[int(((z0>=lo)&(z0<hi)).sum()) for lo,hi in [(.3,.35),(.35,.4),(.4,.45),(.45,.50)]],
        median_pixel=float(offset.norm(dim=1).median()),detected=real.sum(0).tolist(),reason=reason,disagree_vs_RGB=disagreement,modes=modes)
    print(label,reason,disagreement)
    for name in modes:
        print(name, *modes[name].values())
    with open(label+'-forecast.json','w') as f: json.dump(out,f,indent=2)
    with open(label+'-trials.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['seed','z0_m','impact_s','arrived','visible_before_deadline', *all_results.keys()])
        w.writerows(zip(out['seed'],z0.tolist(),impact.tolist(),(pair_times<=deadline_grid[:,None]).sum(1).tolist(),counts(before&valid_detector).tolist(),*(x.int().tolist() for x in all_results.values())))
    if label=='capture': assert [modes[x]['ready'] for x in ('RGB','projection','xyz2mm')]==[105,108,251]
    else:
        ref=np.load('capture.npz')
        for key in ['seed','frame','t','hit','xyz','v']:
            assert np.allclose(data[key],ref[key],atol=1e-7), key
        assert np.allclose(data['T'][:,0],ref['T'][:,0])
        if label!='raised':
            assert np.allclose(data['T'],ref['T'])
        else:
            assert np.allclose(np.einsum('...i,...i->...',data['T'][:,1:,:3,2],ref['T'][:,1:,:3,2]),np.cos(np.deg2rad(10.)))
if __name__=='__main__':
    for name in sys.argv[1:] or ['capture','low','raised','high']:
        evaluate(name)
