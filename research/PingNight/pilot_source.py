"""Bounded GPU pretrain. No renderer, no privileged input to either network."""

import argparse, time, json, math
import torch as t, numpy as np
from torch import nn
from fast import Fast
import os

from pathlib import Path
from stroke import WIDTH


def net():
    m = nn.Sequential(
        nn.Linear(WIDTH, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 7),
    )
    with t.no_grad():
        m[-1].weight[:6] *= 0.08
        m[-1].bias.zero_()
    return m.cuda()


class Batch:
    def __init__(self, n, seed=731):
        t.manual_seed(seed)
        self.a = t.zeros(n, 6, device="cuda")
        warm = Fast(n)
        for _ in range(3):
            warm.step(self.a)
        del warm
        t.cuda.synchronize()
        t.manual_seed(seed)
        self.env = Fast(n)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=t.cuda.current_stream()):
            self.out = self.env.step(self.a)

    def step(self, act):
        self.a.copy_(act)
        self.graph.replay()
        return self.out


def lp(a, m):
    return -0.5 * ((a - m) / 0.35).square().sum(-1)


def step(b, model, opt, k=64):
    ex = []
    with t.no_grad():
        for _ in range(k):
            x = b.env.obs.clone()
            y = model(x)
            a = y[:, :6] + 0.35 * t.randn_like(y[:, :6])
            _, r, d, h, L, g = b.step(a)
            ex.append(
                (
                    x,
                    a,
                    lp(a, y[:, :6]),
                    y[:, 6],
                    r[:, 0].clone(),
                    d[:, 0].clone(),
                    h[:, 0].clone(),
                    g[:, 0].clone(),
                )
            )
        x, a, log, vs, r, done, hits, good = map(t.stack, zip(*ex))
        nv = t.cat([vs[1:], model(b.env.obs)[None, :, 6]], 0)
        gamma = 0.997 * (1.0 - done)
        td = r + gamma * nv - vs
        adv = t.empty_like(td)
        acc = 0.0
        for j in reversed(range(k)):
            acc = td[j] + 0.97 * gamma[j] * acc
            adv[j] = acc
        target = (adv + vs).flatten()
        adv = ((adv - adv.mean()) / (adv.std() + 1e-6)).flatten()
        x = x.flatten(0, 1)
        a = a.flatten(0, 1)
        log = log.flatten()
    tic = t.cuda.Event(enable_timing=True)
    tic.record()
    old = model[-1].weight[:6].detach().clone()
    for _ in range(4):
        for ix in t.randperm(len(x), device="cuda").split(8192):
            y = model(x[ix])
            ratio = t.exp(lp(a[ix], y[:, :6]) - log[ix])
            loss = (
                -t.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                + 0.25 * (target[ix] - y[:, 6]).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            opt.step()
    end = t.cuda.Event(enable_timing=True)
    end.record()
    stats = t.stack(
        [
            r.mean(),
            hits.mean(),
            done.mean(),
            good.mean(),
            (model[-1].weight[:6].detach() - old).abs().max(),
            loss.detach(),
        ]
    ).tolist()
    assert np.isfinite(stats).all() and stats[4] > 0
    return dict(
        reward=stats[0],
        hit_rate=stats[1],
        reset=stats[2],
        valid=stats[3],
        change=stats[4],
        loss=stats[5],
        optim_s=tic.elapsed_time(end) * 0.001,
    )


@t.no_grad()
def validate(model,n,seed,zero=False):
    with t.random.fork_rng(devices=[0]):
        b=Batch(n,seed=seed)
        x=b.env.obs
        active=t.ones(n,1,device='cuda')
        count=t.zeros_like(active)
        band=t.zeros_like(active)
        tenth=t.zeros_like(active)
        e=b.env.params[:,0:1].clone()
        for i in range(625):
            action=model(x)[:,:6]
            x,r,d,f,z,g=b.step(action*0 if zero else action)
            fresh=active*f
            count+=fresh
            band+=fresh*(count>5)*(abs(z-.30)<=.05)
            tenth+=fresh*(count==10)*z
            active*=((1-d)*(count<10))
        valid=count>=10
        assert t.isfinite(x).all() and t.isfinite(tenth).all()
        stable=band>=5
        return dict(n=n,seed=seed,zero=zero,ge5=int((count>=5).sum()),ge10=int(valid.sum()),
            stable=int(stable.sum()),mean=float(count.mean()),cm10=float(tenth[valid].median()*100) if valid.any() else None,
            by_e=[[round(lo,3),int(mask.sum()),int((mask&stable).sum())]
                 for lo,hi in [(.75,.82),(.82,.90),(.90,.98)] for mask in [(e>=lo)&(e<hi)]])

def write_policy(path,model):
    with open(path+'.tmp','wb') as f:
        np.savez(f,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    os.replace(path+'.tmp',path)

def main(a):
    t.manual_seed(a.seed)
    model=net()
    opt=t.optim.Adam(model.parameters(),lr=.00020,eps=1.e-5)
    done=0
    best=-1
    if a.resume:
        ck=t.load(a.tag+'.pt',map_location='cuda',weights_only=True)
        assert ck['n']==a.n and ck['seed']==a.seed
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        done=ck['update']
        best=ck['best']
    elif Path(a.tag+'.pt').exists():
        raise FileExistsError('Use a fresh tag or --resume')
    def record(obj):
        print(json.dumps(obj),flush=True)
        with open(a.tag+'.jsonl','a') as f:f.write(json.dumps(obj)+'\n')
    record(dict(start=done,n=a.n,device=t.cuda.get_device_name(),seed=a.seed))
    if done==0:
        record(dict(baseline=validate(model,a.tests,482930,True)))
    b=Batch(a.n,seed=a.seed+done)
    started=time.perf_counter()
    sec=0
    for k in range(done+1,a.updates+1):
        before=time.perf_counter()
        stats=step(b,model,opt)
        sec+=time.perf_counter()-before
        if k%8==0 or k==done+1:
            record(dict(update=k,train_s=sec,sps=int((k-done)*a.n*64/sec),**stats))
        limit=time.perf_counter()-started>=a.seconds
        if k%a.interval==0 or k==a.updates or limit:
            val=validate(model,a.tests,482930)
            score=val['stable']*(a.tests+1)+val['ge10']
            if score>best:
                best=score
                write_policy(a.tag+'-best.npz',model)
            write_policy(a.tag+'-last.npz',model)
            t.save(dict(model=model.state_dict(),opt=opt.state_dict(),n=a.n,seed=a.seed,
                        update=k,best=best),a.tag+'.pt.tmp')
            os.replace(a.tag+'.pt.tmp',a.tag+'.pt')
            record(dict(checkpoint=k,best=best,validation=val,train_s=sec,
                        elapsed_s=time.perf_counter()-started,peak_MiB=t.cuda.max_memory_allocated()//2**20))
        if limit:break
    model.load_state_dict({k:t.tensor(x,device='cuda') for k,x in np.load(a.tag+'-best.npz').items()})
    for zero in [True,False]:
        record(dict(final=validate(model,a.tests,138465,zero)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--n',type=int,default=4096)
    p.add_argument('--tests',type=int,default=2048)
    p.add_argument('--interval',type=int,default=64)
    p.add_argument('--updates',type=int,default=128)
    p.add_argument('--seconds',type=float,default=1200)
    p.add_argument('--seed',type=int,default=731)
    p.add_argument('--resume',action='store_true')
    t.backends.cuda.matmul.allow_tf32=False
    with t.cuda.stream(t.cuda.Stream()):
        main(p.parse_args())
