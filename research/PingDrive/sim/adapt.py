"""Reproducible PPO continuation and paired evaluation. Offline GPU only."""
import argparse,json,time,os
import torch as t
import numpy as np
from pathlib import Path
import train,stroke,fast
from train import net, Batch, step, write_policy
train.ARCH='tiny'
stroke.configure(3,True)
t.backends.cuda.matmul.allow_tf32=False
def load(model,path):
    with np.load(path) as file:
        model.load_state_dict({k:t.tensor(file[k],device='cuda') for k in file.files})
@t.no_grad()
def validate(model,n,seed,name,lead,mode='random',horizon=430):
    stroke.LEAD=lead
    b=Batch(n,seed=seed)
    env=b.env
    if mode=='centre':
        env.grip.zero_()
        env.grip[:,5]=1.
        env.params[:,0]=.729
        env.params[:,3]=0.
        env.params[:,5]=0.
        env.body[:,:2]*=.4
        env.body[:,3:5]*=.37
    cond=env.params.clone()
    setup=t.cat([env.body,env.grip,env.params],1).clone()
    x=b.obs
    active=t.ones_like(env.tick)
    hits=t.zeros_like(active)
    launched=t.zeros_like(active)
    heights=t.zeros(n,11,device='cuda')
    for i in range(horizon):
        a=model(x)[:,:6]
        x,r,d,f,z,g=b.step(a)
        launched=t.maximum(launched,active*env.running.float())
        fresh=active*f
        hits+=fresh
        heights.scatter_add_(1,hits.long().clamp(max=10),fresh*z)
        active*=((1-d)*(hits<10))
    assert t.isfinite(x).all()
    h=hits.flatten().cpu().numpy()
    ht=heights.cpu().numpy()[:,1:]
    np.savez(name+'.npz',hits=h,heights=ht,setup=setup.cpu().numpy(),launch=launched.flatten().cpu().numpy())
    return dict(name=name,n=n,lead=lead,mean=float(h.mean()),launch=int(launched.sum()),
        ge=[int((h>=i).sum()) for i in range(1,11)],stable=int(((h>=10)&(np.abs(ht[:,5:]-.30)<=.05).all(1)).sum()),
        hist=np.bincount(h.astype(int),minlength=11).tolist(),
        apex_cm=[round(float(np.median(ht[h>=i+1,i]))*100,2) if (h>=i+1).any() else None for i in range(10)])
def compare(a,b):
    x,y=[np.load(i+'.npz') for i in (a,b)]
    assert np.array_equal(x['setup'],y['setup'])
    diff=y['hits']-x['hits']
    ci=np.quantile(diff[np.random.default_rng(733).integers(0,len(diff),size=(1500,len(diff)))].mean(1),[.025,.975])
    return dict(before=a,after=b,delta=float(diff.mean()),ci95=ci.tolist(),wins=int((diff>0).sum()),losses=int((diff<0).sum()))
def main(a):
    start=time.monotonic()
    t.manual_seed(8513)
    model=net()
    load(model,'initial.npz')
    Path(a.out).mkdir()
    os.chdir(a.out)
    def emit(event,**data):
        line=json.dumps(dict(event=event,seconds=round(time.monotonic()-start,2),**data),allow_nan=False)
        with open('events.jsonl','a') as f:f.write(line+'\n')
        print(line,flush=True)
    emit('start',n=a.n,device=t.cuda.get_device_name(),steps=a.steps,lr=a.lr)
    def score(data):return data['mean']
    if a.weights is None:
        best=-1;best_i=-1;lead=.097
        for lead0 in (.070,.097,.115,.135):
            val=validate(model,a.eval_n,808101,'validation-'+str(lead0),lead0)
            emit('initial',**val)
            if score(val)>best:
                best=score(val);best_i=0;lead=lead0
        stroke.LEAD=lead
        write_policy('selected.npz',model)
        opt=t.optim.Adam(model.parameters(),lr=a.lr,eps=1e-5,fused=True)
        b=Batch(a.n,seed=128774)
        train_start=time.monotonic()
        for i in range(1,a.steps+1):
            for group in opt.param_groups:group['lr']=a.lr*(1-.8*i/a.steps)
            stats=step(b,model,opt,k=64,mini=a.n*2)
            if i<=2 or i%5==0:emit('update',iteration=i,mem=t.cuda.max_memory_allocated()//2**20,**stats)
            expired=time.monotonic()-train_start>a.seconds
            if i%a.every==0 or i==a.steps or expired:
                write_policy('u%04d.npz'%i,model)
                result=validate(model,a.eval_n,808101,'val%04d'%i,lead)
                if score(result)>best:
                    best=score(result);best_i=i
                    write_policy('selected.npz',model)
                emit('validation',iteration=i,best_i=best_i,best=best,**result)
            if expired:break
        del b
        write_policy('last.npz',model)
        emit('checkpoint',iterations=i,transitions=i*64*a.n,lead=lead,best_i=best_i)
        Path('config.json').write_text(json.dumps(dict(lead_s=lead,update=best_i,steps=i,n=a.n,lr=a.lr),indent=2))
        weights='selected.npz'
    else:
        lead=a.lead
        weights='../'+a.weights
    for mode in ('random','centre'):
        for key,path,offset in [('prior','../initial.npz',.070),('timing','../initial.npz',lead),('selected',weights,lead)]:
            load(model,path)
            emit('holdout',**validate(model,a.tests,119305 if mode=='random' else 119306,mode+'-'+key,offset,mode))
        for key in ('prior','timing'):
            emit('compare',**compare(mode+'-'+key,mode+'-selected'))
    emit('done')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='run')
    p.add_argument('--lr',type=float,default=4e-5)
    p.add_argument('--n',type=int,default=8192)
    p.add_argument('--tests',type=int,default=4096)
    p.add_argument('--eval-n',type=int,default=2048)
    p.add_argument('--every',type=int,default=25)
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--seconds',type=int,default=205)
    p.add_argument('--lead',type=float,default=.097)
    p.add_argument('--weights')
    with t.cuda.stream(t.cuda.Stream()):main(p.parse_args())
