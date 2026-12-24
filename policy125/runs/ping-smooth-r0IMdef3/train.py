"""Bounded GPU pretrain. No renderer, no privileged input to either network."""

import argparse, time, json, math
import torch as t, numpy as np
from torch import nn
from fast import Fast
import os

from pathlib import Path
from stroke import WIDTH, LAGS
ARCH='mlp'

class Tiny(nn.Module):
    # One causal block. Only the last token's query is needed by the policy.
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(WIDTH,32)
        self.pos=nn.Parameter(t.randn(1,len(LAGS),32)*.05)
        self.q=nn.Linear(32,32)
        self.kv=nn.Linear(32,64)
        self.proj=nn.Linear(32,32)
        self.norm=nn.LayerNorm(32)
        self.ff=nn.Sequential(nn.Linear(32,64),nn.Tanh(),nn.Linear(64,32))

    def forward(self,x):
        u=x.view(-1,len(LAGS),WIDTH)
        tokens=self.embed(u)+self.pos
        now=tokens[:,0]
        q=self.q(now).view(-1,1,2,16)
        k,v=self.kv(tokens).view(-1,len(LAGS),2,2,16).unbind(2)
        weights=((q*k).sum(-1)*.25).softmax(1)
        h=self.norm(now+self.proj((weights[...,None]*v).sum(1).flatten(1)))
        return t.cat([u[:,0],h+self.ff(h)],1)



def net(device="cuda"):
    size={'mlp':WIDTH,'stack':len(LAGS)*WIDTH,'tiny':WIDTH+32}[ARCH]
    m = nn.Sequential(
        *([Tiny()] if ARCH=='tiny' else []),
        nn.Linear(size, 128),
        nn.Tanh(),
        nn.Linear(128, 128),
        nn.Tanh(),
        nn.Linear(128, 7),
    )
    with t.no_grad():
        m[-1].weight[:6] *= 0.08
        m[-1].bias.zero_()
    return m.to(device)


class Batch:
    def __init__(self, n, seed=731, blackout=False, setup=None):
        t.manual_seed(seed)
        self.a = t.zeros(n, 6, device="cuda")
        warm = Fast(n)
        if setup: setup(warm)
        for _ in range(3):
            warm.step(self.a)
        del warm
        t.cuda.synchronize()
        t.manual_seed(seed)
        self.env = Fast(n,blackout=blackout)
        if setup: setup(self.env)
        self.temporal=ARCH!='mlp'
        self.obs=self.env.obs
        if self.temporal:
            self.history=t.zeros(n,max(LAGS)+1,WIDTH,device="cuda")
            self.history[:,0]=self.env.obs
            self.lags=t.tensor(LAGS,device="cuda")
            self.obs=self.history.index_select(1,self.lags).flatten(1)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=t.cuda.current_stream()):
            self.out = self.env.step(self.a)
            if self.temporal:
                past=t.where(self.out[2].bool()[:,:,None],0.,self.history[:,:-1])
                self.history.copy_(t.cat((self.out[0][:,None],past),1))
                self.obs.copy_(self.history.index_select(1,self.lags).flatten(1))
                self.out=(self.obs,*self.out[1:])

    def step(self, act):
        self.a.copy_(act)
        self.graph.replay()
        return self.out


def lp(a, m):
    return -0.5 * ((a - m) / 0.35).square().sum(-1)


def step(b, model, opt, k=64, mini=8192):
    ex = []
    with t.no_grad():
        for _ in range(k):
            x = b.obs.clone()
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
        nv = t.cat([vs[1:], model(b.obs)[None, :, 6]], 0)
        gamma = 0.997 * (1.0 - done)
        td = r + gamma * nv - vs
        adv = t.empty_like(td)
        acc = 0.0
        for j in reversed(range(k)):
            acc = td[j] + 0.97 * gamma[j] * acc
            adv[j] = acc
        target = (adv + vs).flatten()
        # Before the visual gate, actions are ignored and the observation is zero.
        acting=x[:,:,:WIDTH].abs().sum(2)>0
        centre=(adv*acting).sum()/acting.sum().clamp_min(1)
        scale=(((adv-centre)**2*acting).sum()/acting.sum().clamp_min(1)).sqrt()
        adv=(((adv-centre)/(scale+1.e-6))*acting).flatten()
        x = x.flatten(0, 1)
        a = a.flatten(0, 1)
        log = log.flatten()
    tic = t.cuda.Event(enable_timing=True)
    tic.record()
    old = model[-1].weight[:6].detach().clone()
    diagnostics=[]
    for _ in range(4):
        for ix in t.randperm(len(x), device="cuda").split(mini):
            y = model(x[ix])
            ratio = t.exp(lp(a[ix], y[:, :6]) - log[ix])
            loss = (
                -t.minimum(ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]).mean()
                + 0.25 * (target[ix] - y[:, 6]).square().mean()
            )
            with t.no_grad():
                ratio_d=ratio.detach().clamp(min=1.e-18)
                value_loss=(target[ix]-y[:,6]).square().mean()
                diagnostics.append(t.stack([loss.detach()-.25*value_loss,value_loss,
                    ((ratio_d-1)-ratio_d.log()).mean(),((ratio_d-1).abs()>.2).float().mean()]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.7)
            opt.step()
    end = t.cuda.Event(enable_timing=True)
    end.record()
    diagnostics=t.stack(diagnostics).mean(0)
    stats = t.stack(
        [
            r.mean(),
            hits.mean(),
            done.mean(),
            good.mean(),
            (model[-1].weight[:6].detach() - old).abs().max(),
            loss.detach(), *diagnostics.unbind(),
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
        policy_loss=stats[6],value_mse=stats[7],approx_kl=stats[8],clip_fraction=stats[9],
        optim_s=tic.elapsed_time(end) * 0.001,
    )


@t.no_grad()
def validate(model,n,seed,zero=False,blackout=False):
    with t.random.fork_rng(devices=[0]):
        b=Batch(n,seed=seed,blackout=blackout)
        gaps=t.zeros(n,1,device='cuda')
        longest=t.zeros_like(gaps)
        missing=t.zeros_like(gaps)
        total=t.zeros_like(gaps)
        x=b.obs
        active=t.ones(n,1,device='cuda')
        count=t.zeros_like(active)
        band=t.zeros_like(active)
        tenth=t.zeros_like(active)
        group=b.env.grip[:,11:12].clone()
        e=b.env.params[:,0:1].clone()
        accel=b.env.arm.limit.clone()*1.5
        heights=t.zeros(n,11,device='cuda')
        cmd=b.env.params[:,5:6].clone()
        for i in range(625):
            action=model(x)[:,:6]
            x,r,d,f,z,g=b.step(action*0 if zero else action)
            gaps=(gaps+1)*(1-g)*active
            longest=t.maximum(gaps,longest)
            missing+=active*(1-g)
            total+=active
            fresh=active*f
            count+=fresh
            band+=fresh*(count>5)*(abs(z-.30)<=.05)
            tenth+=fresh*(count==10)*z
            heights.scatter_add_(1,count.long().clamp(max=10),fresh*z)
            active*=((1-d)*(count<10))
        valid=count>=10
        assert t.isfinite(x).all() and t.isfinite(tenth).all()
        stable=band>=5
        def bins(x,edges):
            return [[lo,hi,int(mask.sum()),int((stable&mask).sum())]
                for lo,hi in zip(edges,edges[1:]) for mask in [(x>=lo)&(x<hi)]]
        assert (stable<=valid).all()
        p50=[]
        for j in range(1,11):
            reached=count[:,0]>=j
            p50.append([int(reached.sum()),float(100*heights[reached,j].median()) if reached.any() else None])
        return dict(n=n,seed=seed,zero=zero,blackout=blackout,
            grasp=[[name,int(mask.sum()),int((mask&valid).sum()),int((mask&stable).sum())]
                   for j,name in enumerate(['nominal','shift','0-1','1-2','2-3','3-4','4-5']) for mask in [group==j]],
            by_acc=bins(accel,[6.75,7.5,8.25,9.001]),by_cmd_ms=bins(cmd*1000,[50,58,66,74,82,90]),
            height_curve=p50,stable_rate=float(stable.float().mean()),
            missing=float(missing.sum()/total.sum()),gap95_ms=float(longest.quantile(.95)*16),ge5=int((count>=5).sum()),ge10=int(valid.sum()),
            stable=int(stable.sum()),mean=float(count.mean()),cm10=float(tenth[valid].median()*100) if valid.any() else None,
            by_e=[[round(lo,3),int(mask.sum()),int((mask&valid).sum()),int((mask&stable).sum())]
                 for lo,hi in [(.57999,.65),(.65,.70),(.70,.75),(.75,.80),(.80,.90001)] for mask in [(e>=lo)&(e<hi)]])

def write_policy(path,model):
    with open(path+'.tmp','wb') as f:
        np.savez(f,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    os.replace(path+'.tmp',path)

def main(a):
    global ARCH
    ARCH=a.arch
    t.manual_seed(a.seed)
    model=net()
    opt=t.optim.Adam(model.parameters(),lr=.00020,eps=1.e-5)
    done=0
    best=-1
    if a.resume:
        ck=t.load(a.tag+'.pt',map_location='cuda',weights_only=True)
        assert ck.get('arch','mlp')==ARCH and ck['n']==a.n and ck['seed']==a.seed
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        done=ck['update']
        best=ck['best']
    elif Path(a.tag+'.pt').exists():
        raise FileExistsError('Use a fresh tag or --resume')
    def record(obj):
        print(json.dumps(obj),flush=True)
        with open(a.tag+'.jsonl','a') as f:f.write(json.dumps(obj)+'\n')
    record(dict(arch=ARCH,weights=sum(x.numel() for x in model.parameters()),start=done,n=a.n,device=t.cuda.get_device_name(),seed=a.seed))
    if done==0 and not a.quiet:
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
            t.save(dict(arch=ARCH,model=model.state_dict(),opt=opt.state_dict(),n=a.n,seed=a.seed,
                        update=k,best=best),a.tag+'.pt.tmp')
            os.replace(a.tag+'.pt.tmp',a.tag+'.pt')
            record(dict(checkpoint=k,best=best,validation=val,train_s=sec,
                        elapsed_s=time.perf_counter()-started,peak_MiB=t.cuda.max_memory_allocated()//2**20))
        if limit:break
    model.load_state_dict({k:t.tensor(x,device='cuda') for k,x in np.load(a.tag+'-best.npz').items()})
    for zero in ([False] if a.quiet else [True,False]):
        record(dict(final=validate(model,a.tests,138465,zero)))
        record(dict(stress=validate(model,a.tests,138465,zero,True)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arch',choices=['mlp','stack','tiny'],default='mlp')
    p.add_argument('--quiet',action='store_true')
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
