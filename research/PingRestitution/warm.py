"""Only offline simulation. Run from this directory on CPU."""
import numpy as np, torch as t, sys, json
from pathlib import Path
import check_control as cc
from stroke import WIDTH,LAGS
from time import monotonic

@t.inference_mode()
def trial(mode='up',z=.45,seed=0,wait=True,n=400,log='out',side_velocity=1.,hidden_steps=0,radial=1.,calibrated=True,weights='initial.npz',coeff=None,edge=True,inspect=False):
    cfg=dict(np.load('inputs.npz')); data=dict(np.load('matched.npz'))
    ids=np.arange(n)
    net=cc.build('cpu',weights)
    if coeff is not None:
        data['params'][:,0]=coeff
        if edge:
            data['params'][:,3]=np.minimum(data['params'][:,3],1.-.58/data['params'][:,0])
        else:
            data['params'][:,3]=0.
    e=cc.begin(ids,cfg['guess'][ids] if calibrated else None,'cpu',data)
    e.mode=mode
    if mode=='legacy':
        e.running[:]=True
        e.plan[:]=t.tensor([.277,2.67])
        e.obs.copy_(e.observe(e.arm.fk(e.arm.q),e.arm.fk(e.arm.planq),t.zeros(n,6),e.tick))
    else:e.obs.zero_()
    if z is not None:e.body[:,2]=t.as_tensor(z)
    e.body[:,:2]*=radial
    e.body[:,3:5]*=side_velocity
    height=e.body[:,2].clone()
    vxy=e.body[:,3:5].norm(dim=1)
    if seed:t.manual_seed(750014+seed)
    g=t.Generator().manual_seed(5013+seed)
    start=t.randint(5,80,(n,),generator=g) if wait else t.zeros(n,dtype=t.long)
    if wait:e.hold_until=start[:,None]
    if hidden_steps:e.blind_until=start[:,None]+hidden_steps
    release=start*.016
    hist=t.zeros(n,max(LAGS)+1,WIDTH);hist[:,0]=e.obs
    lags=t.tensor(LAGS)
    active=t.ones(n,dtype=t.bool)
    count=t.zeros(n);band=t.zeros_like(count)
    def blank():return t.full((n,),float('nan'))
    first,stereo,arrival,third,enable,prediction,moved,contact2=[blank() for _ in range(8)]
    was_up=t.zeros(n,dtype=t.bool)
    q0=e.arm.q.clone()
    # Shadows of the camera's field of view measured before the drop.
    base=t.cat([e.arm.fk(e.arm.q)[3][:,None],e.cam.T[None,1:,:3].expand(n,-1,-1,-1)],1)
    pixels,vis=e.cam.project(e.body[:,:3],base)
    offscreen=(pixels[:,:,1]<-(1.5+e.cam.f[:,0]*.02/(((e.body[:,None,:3]-base[...,3])*base[...,2]).sum(-1)).clamp(min=.06))).all(1)
    if wait:assert not vis.any()
    def contact(plan,now,hit,ts,done):
        k=active&hit[:,0]&~first.isnan()&contact2.isnan()
        contact2[k]=ts[k,0]
        k=active&hit[:,0]&first.isnan()
        first[k]=ts[k,0]
    # Keep the original simulation code identical to training. A local probe
    # only observes the two calls to the contact law and accepted substep.
    if inspect:
        import fast
        old=fast.bounce
        probe=t.full((n,11,7),float('nan'))
        scratch=[]
        def observed(v,local,spin,normal,off,params):
            y,w=old(v,local,spin,normal,off,params)
            vp=lambda x:(x*normal).sum(1)
            r=off.norm(dim=1)
            coef=params[:,0]*(1-((r-.045)/.030).clamp(0,1)*params[:,3])
            scratch.append(t.stack([vp(v),vp(local),vp(y),r,coef,v[:,2],y[:,2]],1))
            return y,w
        fast.bounce=observed
        def traced(plan,now,hit,ts,done):
            already=first.isfinite().float()
            accepted=(active & hit[:,0]).nonzero().flatten()
            block=t.where(((ts-now)>.008),scratch[1],scratch[0])
            col=(count+already).long().clamp(max=10)
            probe[accepted,col[accepted]]=block[accepted]
            scratch.clear()
            contact(plan,now,hit,ts,done)
        e.log_contact=traced
        peaks=t.full((n,10),float('nan'))
    else:
        e.log_contact=contact
    known=t.full((n,3),float('inf'))
    if mode=='legacy':enable[:]=0
    for step in range(625):
        now=(step+1)*.016
        action=net(hist.index_select(1,lags).flatten(1))[:,:6]
        before=e.running[:,0].clone()
        obs,_,done,hit,h,_=e.step(action)
        hist=t.cat([obs[:,None],hist[:,:-1]],1)
        packet=e.packet
        new=active&stereo.isnan()&packet[:,4].isfinite()
        stereo[new]=now
        known=t.cat([known,packet[:,4:]],1).topk(3,dim=1,largest=False).values
        for i,r in [(0,arrival),(2,third)]:
            k=active&r.isnan()&(known[:,i]<=now)
            r[k]=now
        k=active&e.launch[:,0]
        enable[k]=now;prediction[k]=e.plan[k,0];was_up[k]=e.up_launch[k,0]
        motion=(q0-e.arm.q).abs().amax(1)>1e-6
        k=active&moved.isnan()&motion&~done[:,0].bool()
        assert not (k&~before).any()
        moved[k]=now
        hit=(hit[:,0]>0)&active
        if inspect:
            ix=hit.nonzero().flatten()
            peaks[ix,count[ix].long()]=h[ix,0]
        count+=hit;band+=hit&(count>5)&(abs(h[:,0]-.30)<=.05)
        active&=(done[:,0]<.5)&(count<10)
        if step%10==9 and not active.any():break
    if wait:
        assert not (enable<release).any()
        assert not (stereo<release).any()
    rows=dict(offscreen=offscreen,ids=cfg['ids'][ids],height=height,vxy=vxy,release=release,stereo=stereo,arrival=arrival,third=third,first=first,
        enable=enable,prediction=prediction,up=was_up,moved=moved,second=contact2,count=count,band=band,lag=data['params'][ids,5])
    if inspect:
        fast.bounce=old
        rows.update(contacts=probe,peaks=peaks,central=data['params'][:,0],edge=data['params'][:,3])
    rows={k:np.asarray(v) for k,v in rows.items()}
    np.savez_compressed(log+'.npz',**rows)
    def quant(tensor):
        x=tensor[tensor.isfinite()]
        return np.round(np.percentile(x.numpy()*1000,[10,50,90]),1).tolist() if len(x) else []
    out=dict(n=n,contact=int(first.isfinite().sum()),activated=int(enable.isfinite().sum()),early=int((enable<first).sum()),up=int(was_up.sum()),
            moved_before_hit=int((moved<first).sum()),returns=int((count>0).sum()),ge10=int((count>=10).sum()),stable=int((band>=5).sum()),
            stereo_margin=quant(first-stereo),first_margin=quant(first-arrival),third_margin=quant(first-third),enable_margin=quant(first-enable),moving_margin=quant(contact2-moved))
    print(log,out,flush=True)
    return out
if __name__=='__main__':
    t.set_num_threads(2)
    tic=monotonic()
    for mode in ['up','either']:
        trial(mode=mode,log=mode)
    print(monotonic()-tic)
