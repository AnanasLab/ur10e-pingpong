"""Paired closed-loop runs in the Sorbonne PingField accelerated simulator, CPU or GPU."""
from pathlib import Path
import os, argparse, time,json
import numpy as np
import torch as t
import train, stroke
from fast import Fast
from matrix import G,profiles,repeat
train.ARCH='tiny'
stroke.configure(3.,True,e=.78)
stroke.LEAD=float(os.getenv('LEAD','.115'))
t.set_num_threads(1)
t.backends.cuda.matmul.allow_tf32=False
@t.no_grad()
def run(args):
    n0=args.n
    n=n0*G
    dev=args.device
    model=train.net(dev).eval()
    with np.load(Path(__file__).with_name(args.model+'.npz')) as w:
        model.load_state_dict({k:t.tensor(w[k],device=dev) for k in w.files})
    t.manual_seed(args.seed)
    env=Fast(n,device=dev)
    for v in (env.body,env.params,env.grip):v.copy_(repeat(v))
    if args.grip=='nominal':
        env.grip.zero_()
        env.grip[:,5]=1.
    env.params[:,0]=.78
    env.params[:,3]=0.
    if args.drag=='fixed':env.params[:,1]=.1117
    if args.starts=='field':
        env.body[:,:2]*=.4
        env.body[:,3:5]*=.37
    hist=t.zeros(n,max(stroke.LAGS)+1,stroke.WIDTH,device=dev)
    lags=t.tensor(stroke.LAGS,device=dev)
    def zero(k=1):
        return t.zeros(n,k,device=dev)
    count=zero()
    touches=zero()
    alive=zero()+1
    started=zero()
    peak=zero(8)
    heights=zero(args.cap+1)
    up=zero(args.cap+1)
    rho=zero(args.cap+1)
    impact=t.zeros(n,min(11,args.cap+1),9,device=dev)
    stop=zero()
    seconds=zero()
    initial=t.cat((env.body,env.params,env.grip),1)[:n0].clone()
    if args.native:
        from native import Worlds
        env.native=Worlds(env)
        if args.chunk is not None:
            # Shard the physics only. All workers draw the full original random stream.
            idx=t.arange(n)
            keep=((idx%n0)%3==args.chunk)&((idx//n0)!=2)
            alive[:,0]=keep.float()
            env.native.active=keep.numpy()
    if os.getenv('WHICH'):
        idx=t.arange(n)
        mask=(idx//n0==int(os.getenv('WHICH')))
        alive[:,0]=mask.float()
        env.native.active=mask.numpy()
    if os.getenv('LAST_ONLY'):
        assert args.native and args.chunk is None
        alive[:-n0]=0
        env.native.active=alive[:,0].numpy().astype(bool)
    if args.dynamics:
        from dynamics import Diagnostics
        env.dynamics=Diagnostics(env,alive)
    ts=time.monotonic()
    for i in range(4000):
        act=model(hist.index_select(1,lags).flatten(1))[:,:6]
        obs,_,d,h,z,_=env.step(act)
        hist=t.cat([obs[:,None],hist[:,:-1]],1)
        peak=t.maximum(peak,alive*env.diag)
        started=t.maximum(started,alive*env.did_start)
        touches+=alive*env.touch
        fresh=alive*h
        count+=fresh
        idx=count.long()
        heights.scatter_add_(1,idx,fresh*z)
        up.scatter_add_(1,idx,fresh*env.uptick)
        rho.scatter_add_(1,idx,fresh*env.location)
        impact.scatter_add_(1,idx.clamp(max=impact.shape[1]-1)[:,:,None].expand(-1,-1,9),(fresh*(idx<impact.shape[1])*env.impact)[:,None])
        seconds+=alive*.016
        stop+=alive*d*(count<args.cap)
        alive*=((1.-d)*(count<args.cap))
        if args.native:
            env.native.active=alive[:,0].numpy().astype(bool)
            if not env.native.active.any():break
        if i%100==99:
            print(i,round(time.monotonic()-ts,2),alive.reshape(G,n0).sum(1).tolist(),count.reshape(G,n0).mean(1).tolist())
            if not alive.any():break
    arrays={k:v.cpu().numpy().reshape(G,n0,-1) for k,v in dict(hits=count,touches=touches,heights=heights,up=up,radius=rho,peaks=peak,ended=stop,started=started,seconds=seconds,alive=alive).items()}
    if args.dynamics:
        arrays['motion']=env.dynamics.peaks.cpu().numpy().reshape(G,n0,-1)
    if args.native:
        arrays['free_grip_max']=env.native.err.reshape(G,n0,2)
        arrays['loads']=env.native.save(args.out).reshape(G,n0,7)
    assert all(np.isfinite(a).all() for a in arrays.values())
    if profiles[-1][0]=='check':
        assert all(np.array_equal(a[0],a[-1]) for a in arrays.values()),'paired control mismatch'
    np.savez_compressed(args.out+'.npz',**arrays,impact=impact.cpu().numpy().reshape(G,n0,-1,9),initial=initial.cpu().numpy())
    out=[]
    for j,profile in enumerate(profiles):
        if os.getenv('WHICH') and j!=int(os.getenv('WHICH')):continue
        if os.getenv("LAST_ONLY") and j<G-1: continue
        c=arrays['hits'][j,:,0];z=arrays['heights'][j];v=arrays['up'][j];p=arrays['peaks'][j]
        record=dict(name=profile[0],n=n0,avg=float(c.mean()),med=float(np.median(c)),max=int(c.max()),
            contacts=float(arrays['touches'][j].mean()),atleast={str(k):int((c>=k).sum()) for k in (1,3,5,10,20,50,100,args.cap) if k<=args.cap},
            stable10=int(((c>=10)&(np.abs(z[:,6:11]-.30)<=.05).all(1)).sum()),
            z2=float(np.median(z[c>=2,2])) if (c>=2).any() else None,
            z10=float(np.median(z[c>=10,10])) if (c>=10).any() else None,
            up1=float(np.median(v[c>=1,1])) if (c>=1).any() else None,
            p95=np.percentile(p,95,axis=0).tolist(),timeout=int(arrays['alive'][j].sum()),
            started=int(arrays['started'][j].sum()))
        print(profile[0],round(record['avg'],3),record['med'],record['max'],record['atleast'],record['stable10'],record['up1'],record['z2'],record['z10'])
        out.append(record)
    Path(args.out+'.json').write_text(json.dumps(dict(args=vars(args),settings={k:os.getenv(k) for k in ("J45","GRID","LABSTEP","LIVE","WHICH","SUB","BLADE","DAMP","BAND","LEAD","BIAS","EXTRA")},profiles=profiles,summary=out),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--model',default='selected')
    a.add_argument('--dynamics',action='store_true')
    a.add_argument('--chunk',type=int,choices=[0,1,2])
    a.add_argument('--native',action='store_true')
    a.add_argument('--n',type=int,default=128)
    a.add_argument('--seed',type=int,default=411102)
    a.add_argument('--cap',type=int,default=10)
    a.add_argument('--out',default='pilot')
    a.add_argument('--device',dest='device',default='cpu')
    a.add_argument('--grip',choices=('nominal','random'),default='nominal')
    a.add_argument('--starts',choices=('field','full'),default='field')
    a.add_argument('--drag',choices=('fixed','mixed'),default='fixed')
    run(a.parse_args())
