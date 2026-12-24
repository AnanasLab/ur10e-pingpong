"""On-policy PPO, frozen CPU replicas for Winter rollouts, CUDA network updates."""
from pathlib import Path
import numpy as np, json, time, sys, os, multiprocessing as mp
from roll150 import rollout,RHO,INNOVATION
from profile150 import ctrl

def metrics(batch):
    rows=[r[-1] for r in batch]
    heights=[z for r in rows for z in r['heights']]
    leads=[r['lead'] for r in rows if r['lead'] is not None]
    def mean(a):return float(np.mean(a)) if len(a) else None
    active=[r for r in rows if r['steps']]
    def load_stat(key):return np.median([r[key] for r in active],axis=0).tolist() if active else None
    return dict(n=len(rows),ten_reached=sum(len(r['heights'])>=10 for r in rows),
                qd_rms=load_stat('qd_rms'),qa_rms=load_stat('qa_rms'),motion=load_stat('motion'),motion_peak=load_stat('motion_peak'),load_rms=load_stat('load_rms'),load_peak=load_stat('load_peak'),
                three_in_band=sum(len(r['heights'])>=3 and all(.25<=z<=.35 for z in r['heights'][:3]) for r in rows),
                passive=sum(r['passive'] for r in rows),activated=len(leads),early=sum(r['early'] for r in rows),
                arm_blocked=sum(r['blocked']>0 for r in rows),held=sum(r['held'] for r in rows),
                delay_ms=mean(leads),ret=mean([r['ret'] for r in rows]),
                first_apex_cm=mean([100*r['heights'][0] for r in rows if r['heights']]),
                raw_hits=mean([r['hits'] for r in rows]),apices_25_35=sum(.25<=z<=.35 for z in heights),
                in_band_per_start=sum(.25<=z<=.35 for z in heights)/len(rows),
                ten_in_band=sum(len(r['heights'])>=10 and all(.25<=z<=.35 for z in r['heights'][:10]) for r in rows))

def main():
    directory=Path(sys.argv[1]);seconds=int(sys.argv[2]);nworkers=int(sys.argv[3])
    start=time.monotonic()
    previous=json.loads((directory/'previous.json').read_text())
    elapsed_base=time.time()-previous['start']
    duration=seconds-elapsed_base
    with mp.get_context('fork').Pool(nworkers) as pool:
        import torch as t
        from torch import nn
        t.set_num_threads(1);t.manual_seed(5047)
        t.set_float32_matmul_precision("highest")
        t.cuda.set_per_process_memory_fraction(.20)
        device=t.device('cuda:0')
        from architecture import JointTiny
        net=JointTiny()
        origin=os.environ.get('START_FROM','search1')
        with np.load(directory/(origin+'.npz')) as z:
            net.load_state_dict({k:t.tensor(z[k]) for k in z.files},strict=True)
        with t.no_grad():
            net[5].log_std.fill_(np.log(.009))
        net=net.to(device)
        opt=t.optim.Adam([dict(params=[p for k,p in net.named_parameters() if not k.startswith('5.')],lr=3.e-5),
                          dict(params=net[5].actor.parameters(),lr=1.6e-5),
                          dict(params=net[5].value.parameters(),lr=3.e-4),
                          dict(params=[net[5].log_std],lr=1.e-3)],eps=1.e-5)
        step0=0;steps=0
        def weights():return {k:w.detach().cpu().numpy().copy() for k,w in net.named_parameters()}
        def save(tag,step):
            tmp=directory/'save.tmp'
            t.save(dict(accel=ctrl.ACC[:6].tolist(),update=step,model=net.state_dict(),optimizer=opt.state_dict(),steps=steps),tmp)
            tmp.replace(directory/(tag+'.pt'))
            np.savez(directory/'save.npz',**weights())
            (directory/'save.npz').replace(directory/(tag+'.npz'))
        def log(name,obj):
            line=json.dumps(obj,allow_nan=False)
            with open(directory/name,'a') as f:print(line,file=f)
            if name=='metrics.jsonl':print(line,flush=True)
        def cpu(a):return t.as_tensor(a,device=device)
        def lp(act,mu,prev_act,prev_mu,first):
            # Conditional likelihood in the Gaussian AR(1) process at fixed history.
            residual=act-mu
            z=t.where(first[:,None],residual,(residual-RHO*(prev_act-prev_mu))/INNOVATION)
            logs=net[5].log_std
            return (-.5*(z*t.exp(-logs)).square()-logs).sum(1)
        def batch(start_seed,count,std,horizon,test):
            frozen=weights()
            return list(pool.imap(rollout,[(k,frozen,std,horizon,test) for k in range(start_seed,start_seed+count)],chunksize=1))
        print(json.dumps(dict(planner=dict(mode="direct_aligned_joint_targets",init=origin,rho=RHO,unit='radians',filter=None,manual_weights=False,initial_std_rad=net[5].log_std.detach().exp().cpu().tolist(),baseline=None,trunk="j9u64",actor_head="independent_q6",features=314,limits=[ctrl.MIN[:6].tolist(),ctrl.MAX[:6].tolist()]),gpu=t.cuda.get_device_name(device),workers=nworkers,budget_s=duration,deadline=previous["start"]+seconds,resume_update=step0,resume_steps=steps,optimizer_states=len(opt.state),accel=ctrl.Controller.step.__globals__["ACC"][:6].tolist(),brake=ctrl.BRAKE[:6].tolist(),contact_hz=16000,eval_hz=24000,
                              torch=t.__version__,pid=os.getpid(),start=time.time())),flush=True)
        best=(-1,-1,-1,-1e9);update=step0
        save('initial',step0)
        while time.monotonic()-start<duration and not (directory/'finish').exists():
            if update%20==0 or update==step0:
                val=batch(80000,40,0.,365,True)
                m=metrics(val)
                log('metrics.jsonl',dict(phase='eval',update=update,steps=steps,elapsed=time.monotonic()-start,**m))
                for *_,r in val:log('validation.jsonl',dict(update=update,**r))
                score=m['ten_in_band'],m['ten_reached'],m['in_band_per_start'],m['ret']
                if score>best:
                    best=score;save('best',update)
            if time.monotonic()-start>=duration or (directory/'finish').exists():break
            update+=1
            std=net[5].log_std.detach().exp().cpu().numpy().copy()
            jobs=batch(6200000+update*64,40,std,365,False)
            for *_,r in jobs:log('training.jsonl',dict(update=update,**r))
            rows=[r for r in jobs if len(r[0])]
            x,a,reward=[cpu(np.concatenate([r[j] for r in rows])) for j in range(3)]
            steps+=len(x)
            ends=np.cumsum([len(r[0]) for r in rows])
            prev=t.arange(len(x),device=device)-1
            first=t.zeros(len(x),device=device,dtype=t.bool)
            first[0]=True
            first[ends[:-1]]=True
            prev[first]+=1
            with t.no_grad():
                y=net(x)
                if update==1 or update%50==0:
                    from player150 import evaltiny
                    ref=evaltiny(x[:128].cpu().numpy(),weights())
                    err=float(np.max(np.abs(y[:128,:6].cpu().numpy()-ref[:,:6])))
                    log('replica.jsonl',dict(update=update,max_mu_error=err))
                lp0=lp(a,y[:,:6],a[prev],y[prev,:6],first)
                vs=y[:,6]
                gamma=t.full_like(vs,.997);gamma[ends-1]=0.
                td=reward+gamma*t.roll(vs,-1)-vs
                arr=td.cpu().numpy();discount=gamma.cpu().numpy()
                adv_np=np.empty_like(arr);v=0.
                for k in range(len(arr)-1,-1,-1):
                    v=arr[k]+discount[k]*.985*v;adv_np[k]=v
                adv=cpu(adv_np)
                target=vs+adv
                adv=(adv-adv.mean())/(adv.std()+1.e-6)
            old=net[5].actor.weight.detach().clone()
            diag=[]
            for ep in range(4):
                for ix in t.randperm(len(x),device=device).split(1024):
                    y,prior=net(x[t.cat([ix,prev[ix]])]).chunk(2)
                    logratio=lp(a[ix],y[:,:6],a[prev[ix]],prior[:,:6],first[ix])-lp0[ix]
                    ratio=t.exp(logratio)
                    actor=-t.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                    critic=(target[ix]-y[:,6]).square().mean()
                    loss=actor+.25*critic
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    for group in opt.param_groups:
                        nn.utils.clip_grad_norm_(group['params'],.7,error_if_nonfinite=True)
                    opt.step()
                    with t.no_grad():
                        diag.append(t.stack([actor.detach(),critic.detach(),((ratio-1)-logratio).mean(),((ratio-1).abs()>.2).float().mean()]))
            policy,vf,kl,clip=t.stack(diag).mean(0).tolist()
            change=float((net[5].actor.weight.detach()-old).abs().max())
            save('last',update)
            if update%200==0:save('update%06d'%update,update)
            log('metrics.jsonl',dict(phase='train',update=update,steps=steps,elapsed=time.monotonic()-start,policy=policy,critic=vf,
                    kl=kl,clip=clip,change=change,std_rad=std.tolist(),peak_mb=t.cuda.max_memory_allocated()//2**20,**metrics(jobs)))
        save('final',update)
        log('metrics.jsonl',dict(phase='finished',update=update,steps=steps,elapsed=time.monotonic()-start))
if __name__=='__main__':main()


