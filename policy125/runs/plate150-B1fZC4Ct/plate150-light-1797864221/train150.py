"""On-policy PPO, frozen CPU replicas for Winter rollouts, CUDA network updates."""
from pathlib import Path
import numpy as np, json, time, sys, os, multiprocessing as mp
from roll150 import rollout
from profile150 import ctrl
from player150 import Player

def metrics(batch):
    rows=[r[-1] for r in batch]
    heights=[z for r in rows for z in r['heights']]
    leads=[r['lead'] for r in rows if r['lead'] is not None]
    def mean(a):return float(np.mean(a)) if len(a) else None
    active=[r for r in rows if r['steps']]
    def load_stat(key):return np.median([r[key] for r in active],axis=0).tolist() if active else None
    return dict(n=len(rows),load_rms=load_stat('load_rms'),load_peak=load_stat('load_peak'),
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
        t.cuda.set_per_process_memory_fraction(.20)
        device=t.device('cuda:0')
        net=nn.Sequential(nn.Linear(156,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,7)).to(device)
        with t.no_grad():
            net[-1].weight[:6]*=.03;net[-1].bias[:6].zero_()
        opt=t.optim.Adam(net.parameters(),lr=2.5e-4,eps=1.e-5)
        saved=t.load(directory/'resume.pt',map_location='cpu',weights_only=True)
        net.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        step0=saved['update']
        steps=saved['steps']
        t.manual_seed(5047+step0)
        def weights():return [w.detach().cpu().numpy().copy() for w in net.parameters()]
        def save(tag,step):
            tmp=directory/'save.tmp'
            t.save(dict(accel=ctrl.ACC[:6].tolist(),update=step,model=net.state_dict(),optimizer=opt.state_dict(),steps=steps),tmp)
            tmp.replace(directory/(tag+'.pt'))
            np.savez(directory/'save.npz',*weights())
            (directory/'save.npz').replace(directory/(tag+'.npz'))
        def log(name,obj):
            line=json.dumps(obj,allow_nan=False)
            with open(directory/name,'a') as f:print(line,file=f)
            if name=='metrics.jsonl':print(line,flush=True)
        def cpu(a):return t.as_tensor(a,device=device)
        def lp(a,m):return -.5*((a-m)/std).square().sum(1)
        def batch(start_seed,count,std,horizon,test):
            frozen=weights()
            return list(pool.imap(rollout,[(k,frozen,std,horizon,test) for k in range(start_seed,start_seed+count)],chunksize=1))
        print(json.dumps(dict(planner=dict(mode=Player.mode,lead=Player.lead,gain=Player.gain,follow=Player.follow),gpu=t.cuda.get_device_name(device),workers=nworkers,budget_s=duration,deadline=previous["start"]+seconds,resume_update=step0,resume_steps=steps,optimizer_states=len(opt.state),accel=ctrl.Controller.step.__globals__["ACC"][:6].tolist(),brake=ctrl.BRAKE[:6].tolist(),contact_hz=16000,eval_hz=24000,
                              torch=t.__version__,pid=os.getpid(),start=time.time())),flush=True)
        best=(-1,-1,-1e9);update=step0
        save('initial',step0)
        with np.load(directory/'resume.npz') as prev:
            if not all(np.array_equal(w,prev[k]) for w,k in zip(weights(),prev.files,strict=True)):
                raise ValueError('Resume weights differ from the final previous checkpoint')
        while time.monotonic()-start<duration and not (directory/'finish').exists():
            if update%20==0 or update==step0:
                val=batch(80000,40,0.,365,True)
                m=metrics(val)
                log('metrics.jsonl',dict(phase='eval',update=update,steps=steps,elapsed=time.monotonic()-start,**m))
                for *_,r in val:log('validation.jsonl',dict(update=update,**r))
                score=m['ten_in_band'],m['in_band_per_start'],m['ret']
                if score>best:
                    best=score;save('best',update)
            if time.monotonic()-start>=duration:break
            update+=1
            std=.45-.21*min(1.,(elapsed_base+time.monotonic()-start)/seconds)
            jobs=batch(300000+update*64,40,std,365,False)
            for *_,r in jobs:log('training.jsonl',dict(update=update,**r))
            rows=[r for r in jobs if len(r[0])]
            x,a,reward=[cpu(np.concatenate([r[j] for r in rows])) for j in range(3)]
            steps+=len(x)
            ends=np.cumsum([len(r[0]) for r in rows])
            with t.no_grad():
                y=net(x)
                lp0=lp(a,y[:,:6])
                vs=y[:,6]
                gamma=t.full_like(vs,.997);gamma[ends-1]=0.
                td=reward+gamma*t.roll(vs,-1)-vs
                arr=td.cpu().numpy();discount=gamma.cpu().numpy()
                adv_np=np.empty_like(arr);v=0.
                for k in range(len(arr)-1,-1,-1):
                    v=arr[k]+discount[k]*.97*v;adv_np[k]=v
                adv=cpu(adv_np)
                target=vs+adv
                adv=(adv-adv.mean())/(adv.std()+1.e-6)
            old=net[-1].weight[:6].detach().clone()
            diag=[]
            for ep in range(4):
                for ix in t.randperm(len(x),device=device).split(1024):
                    y=net(x[ix])
                    ratio=t.exp(lp(a[ix],y[:,:6])-lp0[ix])
                    actor=-t.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()
                    critic=(target[ix]-y[:,6]).square().mean()
                    loss=actor+.25*critic
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),.7,error_if_nonfinite=True)
                    opt.step()
                    with t.no_grad():
                        diag.append(t.stack([actor.detach(),critic.detach(),((ratio-1)-t.log(ratio)).mean(),((ratio-1).abs()>.2).float().mean()]))
            policy,vf,kl,clip=t.stack(diag).mean(0).tolist()
            change=float((net[-1].weight[:6].detach()-old).abs().max())
            save('last',update)
            if update%200==0:save('update%06d'%update,update)
            log('metrics.jsonl',dict(phase='train',update=update,steps=steps,elapsed=time.monotonic()-start,policy=policy,critic=vf,
                    kl=kl,clip=clip,change=change,std=std,peak_mb=t.cuda.max_memory_allocated()//2**20,**metrics(jobs)))
        save('final',update)
        log('metrics.jsonl',dict(phase='finished',update=update,steps=steps,elapsed=time.monotonic()-start))
if __name__=='__main__':main()

