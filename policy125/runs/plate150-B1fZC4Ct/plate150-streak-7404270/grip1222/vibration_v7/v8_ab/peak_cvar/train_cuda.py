"""On-policy direct joint Tiny PPO. All world states, transitions, GAE and optimization stay on CUDA."""
from cudaenv import *
import math,sys,os
from torch import nn
from torch.nn.utils import clip_grad_norm_
N=int(sys.argv[1]);H=int(sys.argv[2]);MINI=int(sys.argv[3])
deadline=float(sys.argv[4])
seed=1223901
lib,fit=settings()
sm=t.cuda.get_device_properties(0).multi_processor_count
print('MPS SM',sm,flush=True)
if sm>85:raise RuntimeError('MPS budget exceeded')
net=network('start.npz')
anchor=network('start.npz').requires_grad_(False)
value_net=network('start.npz')
value_net.load_state_dict(t.load('critic_init.pt',map_location='cpu',weights_only=True)['critic'])
gamma=.9995
beta=float(Path("beta").read_text())
warm_end=time.time()+60
def value(x):return value_net(x)[:,6]

t.manual_seed(seed)
opt=t.optim.Adam([dict(params=[p for k,p in net.named_parameters() if k!='cross' and not k.startswith('5.')],lr=1.5e-5),
                  dict(params=list(net[5].actor.parameters())+[net.cross],lr=7.e-6),
                  dict(params=value_net[5].value.parameters(),lr=2.0e-4),
                  dict(params=[p for k,p in value_net.named_parameters() if not k.startswith("5.") and k!="cross"],lr=1.5e-5),
                  dict(params=[net[5].log_std],lr=4.e-4)],eps=1.e-5,fused=True)
rho=math.exp(-1/6);innovation=math.sqrt(1-rho*rho)
def buf(*shape):return t.zeros(*shape,device='cuda')
def log(**kwargs):
    s=json.dumps(kwargs,allow_nan=False)
    print(s,flush=True)
    with open('history.jsonl','a') as f:print(s,file=f)
def save(label,step):
    state={k:v.detach().cpu() for k,v in net.state_dict().items()}
    np.savez('write.tmp.npz',**{k:v.numpy() for k,v in state.items()})
    os.replace('write.tmp.npz',label+'.npz')
    t.save(dict(model=state,critic=value_net.state_dict(),step=step,optimizer=opt.state_dict(),samples=total), 'write.tmp.pt')
    os.replace('write.tmp.pt',label+'.pt')
world=World(lib,N)
world.reset(seed)
val=World(lib,400,True)
def likelihood(a,y,prev,yp,first):
    residual=a-y[:,:6]
    z=t.where(first.bool(),residual,(residual-rho*(prev-yp[:,:6]))/innovation)
    sigma=net[5].log_std
    return (-.5*(z*t.exp(-sigma)).square()-sigma).sum(1)
X=buf(H+1,N,314);A=buf(H+1,N,6);Y=buf(H+1,N,7)
TR=buf(H,N,4)
R=buf(H+1,N,6)
V=buf(H,N)
boot=buf(H,N)
def gae_step(r,code,v,g,base,active):
    return (r+gamma*((code!=1)*v+.985*(code==0)*g)-base)*active

old=buf(H,N);adv=buf(H,N);target=buf(H,N)
@t.no_grad()
def collect():
    X[0].copy_(X[-1]);A[0].copy_(A[-1])
    Y[0].copy_(net(X[0]));R[0].copy_(anchor(X[0])[:,:6])
    world.stats.zero_()
    sigma=net[5].log_std.exp()
    for i in range(H):
        X[i+1].copy_(world.x)
        V[i].copy_(value(world.x));R[i+1].copy_(anchor(world.x)[:,:6]);y=net(world.x);Y[i+1].copy_(y)
        eps=t.randn_like(A[0])*sigma
        a=y[:,:6]+t.where(world.first.bool(),eps,rho*(A[i]-Y[i,:,:6])+innovation*eps)
        A[i+1].copy_(a)
        world.advance(a)
        TR[i].copy_(world.transition)
        old[i].copy_(likelihood(a,y,A[i],Y[i],TR[i,:,1:2]))
    v=value(world.x)
    g=t.zeros_like(v)
    for i in range(H-1,-1,-1):
        code=TR[i,:,3]
        boot[i].copy_((code==2)*v)
        g=gae_step(TR[i,:,2],code,v,g,V[i],TR[i,:,0])
        v=V[i];adv[i].copy_(g);target[i].copy_(v+g)
    weight=TR[:,:,0]
    count=weight.sum().clamp_min(1.)
    adv.sub_(adv.sum()/count).mul_(weight)
    adv.div_((adv.square().sum()/count+1.e-8).sqrt())

@t.no_grad()
def val_chunk():
    for _ in range(10):
        val.advance(net(val.x)[:,:6].contiguous())
def graph(fn):
    s=t.cuda.Stream()
    s.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(s):fn()
    t.cuda.current_stream().wait_stream(s)
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g):fn()
    return g
log(phase='init',utc=time.time(),deadline=deadline,n=N,horizon=H,mini=MINI,seed=seed,device=t.cuda.get_device_name(),fit=fit.tolist(),start='start.npz',objective='peak_cvar',train_caps=[5,100,100,500],kl_beta=beta,warm_end=warm_end,validation_cap=100,gamma=gamma,gae_lambda=.985,parent='v8 best 172c3cea9f0b',std=net[5].log_std.exp().tolist())
val.reset(14445)
vg=graph(val_chunk)
roll=graph(collect)
world.reset(seed);X.zero_();A.zero_()
xf=X.flatten(0,1);af=A.flatten(0,1);oldf=old.flatten()
mask=TR[:,:,0].reshape(-1);first=TR[:,:,1:2].reshape(-1,1)
tf=target.flatten();advf=adv.flatten()
rf=R.flatten(0,1)
def update(warm):
    diags=[]
    before=net[5].actor.weight.detach().clone()
    for epoch in range(4):
        for ix in t.randperm(N*H,device='cuda').split(MINI):
            w=mask[ix];n=w.sum().clamp_min(1.)
            y,yp=net(xf[t.cat((ix+N,ix))]).chunk(2)
            lp=likelihood(af[ix+N],y,af[ix],yp,first[ix])
            lr=(lp-oldf[ix])*w
            ratio=t.exp(lr)
            a=advf[ix]
            actor=-(w*t.minimum(ratio*a,ratio.clamp(.8,1.2)*a)).sum()/n
            critic=(w*(value(xf[ix+N])-tf[ix]).square()).sum()/n
            # Conditional KL for AR(1) exploration, evaluated at the same previous action.
            d=y[:,:6]-rf[ix+N]
            z=t.where(first[ix].bool(),d,(d-rho*(yp[:,:6]-rf[ix]))/innovation)
            ls=net[5].log_std-anchor[5].log_std
            kl=.5*(t.expm1(2*ls)-2*ls+(z*t.exp(-anchor[5].log_std)).square()).sum(1)
            reg=(kl*w).sum()/n
            loss=.25*critic if warm else actor+.25*critic+beta*reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for group in opt.param_groups:
                clip_grad_norm_(group['params'],.7,foreach=True)
            opt.step()
            with t.no_grad():
                diags.append(t.stack([actor.detach(),critic.detach(),(w*(ratio-1-lr)).sum()/n,(w*((ratio-1).abs()>.2)).sum()/n,reg.detach()]))
    vals=t.stack(diags).mean(0)
    return t.cat([vals,(net[5].actor.weight.detach()-before).abs().max().view(1)]).tolist()

eta=16.;step=0;total=0;wall=time.monotonic();best=None;beststep=0
def check(step):
    global best,beststep
    val.reset(14445)
    for _ in range(500):vg.replay()
    a=val.stats.cpu().numpy()
    assert np.isfinite(a).all() and (a[:,0]==1).all()
    result=report(a)
    h=val.heights.cpu().numpy()
    assert result['hundred_ge25']==int(((a[:,1]==100)&(h.min(1)>=.25)).sum())
    result.update(old_band=int(((a[:,1]==100)&(h.min(1)>=.25)&(h.max(1)<=.35)).sum()),
                  median_cm=float(np.median(h[h>0])*100),p95_cm=float(np.percentile(h[h>0],95)*100),
                  max_cm=float(h.max()*100),horizon_count=int((a[:,7]>=4800).sum()))
    result.update(edge65_pct=float(100*a[:,23].sum()/max(1,a[:,22].sum())),clean100=int(((a[:,1]>=100)&(a[:,23]==0)).sum()))
    levels=np.median(a[a[:,1]>=10,26:34],axis=0)
    result.update(band=levels.tolist())
    result.update(p95=float(np.percentile(a[:,34],95)),cvar95=float(np.sort(a[:,34])[-20:].mean()),eta=eta)
    score=result['mean']-1.5*result['cvar95']-4*float(levels[3])-2*float(levels[1])+5*result['clean100']/len(a),result['hundred'],result['hundred_ge25'],result['good'],result['ret']
    if best is None or score>best:
        best=score;beststep=step;save('best',step)
        np.savez('best.val.npz',stats=a,heights=val.heights.cpu().numpy())
    log(phase='validation',update=step,elapsed=time.monotonic()-wall,best=beststep,**result)
save("initial",0)
check(0)
warm=True
while time.time()<deadline and not Path('finish').exists():
    start=time.monotonic()
    roll.replay()
    count=int(mask.sum().item())
    sample_s=time.monotonic()-start
    if warm and time.time()>=warm_end:
        warm=False
        assert all(t.equal(p,q) for p,q in zip(net.parameters(),anchor.parameters()))
        log(phase='warm_end',update=step,actor_identical=True,elapsed=time.monotonic()-wall)
        save('warm',step)
        check(step)
    if step%5==0:
        rows=world.stats.cpu().numpy()
        peaks=rows[(rows[:,0]>0)&(rows[:,8]>0),34]
        if len(peaks)>100:
            eta=.9*eta+.1*float(np.percentile(peaks,95))
            assert lib.set_eta(ct.c_float(eta))==0
    diag=update(warm)
    if not np.isfinite(diag).all():raise ArithmeticError('nonfinite PPO metrics')
    step+=1;total+=count
    if step<=3 or step%5==0:
        rows=world.stats.cpu().numpy()
        log(phase='train',warm=warm,cut=int((TR[:,:,3]==2).sum()),boot_mean=float(boot.sum()/(TR[:,:,3]==2).sum().clamp_min(1)),short_max=float(rows[:N//4,1].max()),long_max=float(rows[3*N//4:,1].max()),update=step,elapsed=time.monotonic()-wall,samples=total,rate=total/(time.monotonic()-wall),active=count,collect_s=sample_s,iteration_s=time.monotonic()-start,loss=diag,std=net[5].log_std.exp().tolist(),maxGB=t.cuda.max_memory_allocated()/1e9,**report(rows))
    if step==1 or step%10==0:save('last',step)
    if step in (1,5,10) or step%40==0:check(step)
    if step%500==0:save('step%06d'%step,step)
check(step)
save('final',step)
log(phase='finished',update=step,samples=total,best=beststep)

