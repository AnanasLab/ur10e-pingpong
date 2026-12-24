"""Six wall-clock hours of PPO, including validation. No rendering or robot IO."""
import time, os, json, math, sys, argparse
from pathlib import Path
import numpy as np
import torch as t
import train, stroke, fast
from train import Batch, write_policy, validate, step

def save_json(path,value):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    tmp.replace(path)

def save_pt(path,ck):
    t.save(ck,path+'.tmp')
    os.replace(path+'.tmp',path)

def main(a):
    train.ARCH='tiny'
    stroke.configure(6,True)
    assert tuple(fast.ACC_RANGE)==(4.5,6.)
    t.manual_seed(a.seed)
    model=train.net()
    with np.load('more-best.npz') as z:
        model.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    opt=t.optim.Adam(model.parameters(),lr=a.lr,eps=1.e-5,fused=True)
    folder=Path(a.out)
    folder.mkdir(exist_ok=True)
    os.chdir(folder)
    Path('snapshots').mkdir(exist_ok=True)
    k=steps=0
    best=-1
    best_k=-1
    train_s=0.
    if Path('last.pt').exists():
        ck=t.load('last.pt',map_location='cuda',weights_only=True)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        k=ck['update']
        steps=ck['steps']
        train_s=ck['train_s']
        best,best_k=ck['best'],ck['best_k']
    start=a.deadline-a.seconds
    def elapsed():
        return time.time()-start
    def left():
        return a.deadline-time.time()
    def log(event,**kw):
        row=dict(event=event,unix_s=time.time(),elapsed_s=round(elapsed(),3),
                 train_s=round(train_s,3),update=k,steps=steps,n=a.n,**kw)
        txt=json.dumps(row,allow_nan=False)
        print(txt,flush=True)
        with open('metrics.jsonl','a') as f:f.write(txt+'\n')
        save_json('status.json',row)
    cfg=dict(**vars(a),start=start,arch='tiny',seed_weights='more-best.npz',device=t.cuda.get_device_name(),
             optimizer='Adam fused, cosine decay',epochs=4,horizon=64,action_sigma=.35,gamma=.997,gae=.97,
             training_mode='simulated three cameras 60 Hz, no RGB',acceleration=fast.ACC_RANGE,
             st_rise=stroke.RISE,st_cap=stroke.CAP,st_slope=stroke.SLOPE,restitution=fast.E_RANGE,
             friction=fast.MU_RANGE,torch=str(t.__version__),cuda=str(t.version.cuda))
    save_json('config.json',cfg)
    log('start',config=cfg)
    def save(which):
        ck={'arch':'tiny','model':model.state_dict(),'opt':opt.state_dict(),'n':a.n,'seed':a.seed,
            'update':k,'steps':steps,'train_s':train_s,'best':best,'best_k':best_k,'config':cfg}
        save_pt(which+'.pt',ck)
        write_policy(which+'.npz',model)
    def check(stress=False):
        nonlocal best,best_k
        val=validate(model,a.tests,482930)
        score=val['stable']*(a.tests+1)+val['ge10']
        if score>best:
            best=score
            best_k=k
            save('best')
        save('last')
        write_policy(f'snapshots/u{k:07d}.npz',model)
        extra=validate(model,a.tests,482930,blackout=True) if stress and left()>15 else None
        log('validation',val=val,stress=extra,best_update=best_k,best_stable=best//(a.tests+1))
    if k==0:check(True)
    b=Batch(a.n,seed=a.seed+k+29473)
    limits=b.env.arm.limit
    log('batch',min_acc=float(limits.min()),mean_acc=float(limits.mean()),max_acc=float(limits.max()))
    next_ck=elapsed()+a.every
    next_eval=elapsed()+(45 if not k else a.validate)
    next_stress=elapsed()+a.stress
    while left()>a.reserve:
        before=time.monotonic()
        lr=a.lr*(.10+.90*.5*(1+math.cos(math.pi*min(max(elapsed()/a.seconds,0.),1.))))
        for g in opt.param_groups:g['lr']=lr
        stats=step(b,model,opt,mini=a.mini)
        dur=time.monotonic()-before
        k+=1
        steps+=a.n*64
        train_s+=dur
        log('train',lr=lr,sps=round(a.n*64/dur),avg_sps=round(steps/train_s),update_s=dur,
            peak_MiB=t.cuda.max_memory_allocated()//2**20,**stats)
        if elapsed()>=next_eval and left()>a.reserve+8:
            use_stress=elapsed()>=next_stress
            check(use_stress)
            if use_stress:next_stress=elapsed()+a.stress
            next_eval=elapsed()+a.validate
            next_ck=elapsed()+a.every
        elif elapsed()>=next_ck:
            save('last')
            next_ck=elapsed()+a.every
    save('last')
    if left()>12:check()
    log('train_end',best_update=best_k,best_stable=best//(a.tests+1))
    with np.load('best.npz') as z:
        model.load_state_dict({k:t.tensor(z[k],device='cuda') for k in z.files})
    result={}
    for key in ['holdout','holdout_stress']:
        if left()<5:break
        result[key]=validate(model,2048,138465,blackout='stress' in key)
        log(key,val=result[key],best_update=best_k)
    log('finished',best_update=best_k,**result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='run')
    p.add_argument('--n',type=int,default=49152)
    p.add_argument('--mini',type=int,default=98304)
    p.add_argument('--lr',type=float,default=.00015)
    p.add_argument('--tests',type=int,default=4096)
    p.add_argument('--validate',type=int,default=180)
    p.add_argument('--every',type=int,default=60)
    p.add_argument('--stress',type=int,default=900)
    p.add_argument('--seed',type=int,default=731)
    p.add_argument('--seconds',type=int,default=21600)
    p.add_argument('--deadline',type=int,required=True)
    p.add_argument('--reserve',type=int,default=22)
    t.backends.cuda.matmul.allow_tf32=False
    with t.cuda.stream(t.cuda.Stream()):
        main(p.parse_args())
