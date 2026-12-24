"""Sim-only paired PPO. Two independent branches with identical initialization and seeds."""
import torch as t,numpy as np,train,stroke,json,math,sys,time
HEIGHT=1.5
BAND=1.
DAMPING=1.
WEIGHT=0.
ROBUST=False
from pathlib import Path
from train import Batch
t.backends.cuda.matmul.allow_tf32=False
train.ARCH='tiny';stroke.configure(3.,True,e=.78);stroke.LEAD=.115
def net(file):
    m=train.net()
    with np.load(file) as w:m.load_state_dict({k:t.tensor(w[k],device='cuda') for k in w.files})
    return m
def configure(mode,lam):
    def sample(r,p,b,g):
        if mode=='field':
            p[:,0]=.78;p[:,1]=.1117;p[:,3]=0.
            b[:,:2]*=.4;b[:,3:5]*=.37
            g.zero_();g[:,5]=1.
        elif mode=='train':
            # 50% target stand, 50% varied near target with tilt, offset and edge losses.
            # Use an independent selector (reserved random variable 18).
            field=r[18]<.50
            p[:,0:1]=t.where(field,.78,.74+.08*r[8])
            p[:,1:2]=t.where(field,.1117,p[:,1:2])
            p[:,3:4]=t.where(field,0.,p[:,3:4])
            b[:,:2]*=t.where(field,.4,1.)
            b[:,3:5]*=t.where(field,.37,1.)
            g.masked_fill_(field,0.);g[:,5:6]=t.where(field,1.,g[:,5:6])
        elif mode=='random':
            p[:,0:1]=.74+.08*r[8]
        elif mode!='wide':raise ValueError(mode)
    def setup(env):
        env.sampling=sample;env.penalty=lam
        env.height_tracking=HEIGHT
        env.jerk_weight=WEIGHT
        resp=env.arm.response
        resp.modes='random' if (ROBUST and mode=='train') else 'fixed'
        resp.factor=BAND
        resp.damping=DAMPING
        env.sample(env.tick==0)
    return setup
@t.no_grad()
def measure(m,n,seed,mode,cap=10):
    with t.random.fork_rng(devices=[0]):
        b=Batch(n,seed,setup=configure(mode,0.))
        env=b.env
        initial=t.cat((env.body,env.params,env.grip),1).clone()
        a=t.ones(n,1,device='cuda')
        count=t.zeros_like(a); band=t.zeros_like(a); seconds=t.zeros_like(a)
        total=t.zeros(n,5,device='cuda');pk=t.zeros_like(total)
        h=t.zeros(n,cap+1,device='cuda');started=t.zeros_like(a)
        for k in range(80+48*cap):
            x,r,d,f,z,g=b.step(m(b.obs)[:,:6])
            active=a*env.did_start
            started+=active
            fresh=f*a
            count+=fresh
            h.scatter_add_(1,count.long(),fresh*z)
            band+=fresh*(count>5)*(count<=10)*((z-.3).abs()<=.05)
            seconds+=a*.016
            total+=active*env.loads.stats.mean(1)
            pk=t.maximum(pk,active*env.loads.stats.amax(1))
            a*=((1-d)*(count<cap))
        vals=t.cat([count,band,started,seconds,a,(total/started.clamp_min(1)).sqrt(),pk.sqrt(),h],1)
        assert t.isfinite(vals).all()
        return initial.cpu().numpy(),vals.cpu().numpy()
def summary(x):
    ok=x[:,0]>=10
    return dict(n=len(x),ge10=int(ok.sum()),stable=int((x[:,1]>=5).sum()),mean=x[:,0].mean().item(),timeout=int(x[:,4].sum()),
        z10=round(float(np.median(x[ok,25])),4) if ok.any() else None,
        rms=np.median(x[ok,5:10],axis=0).round(4).tolist() if ok.any() else [],
        p95_peak=np.percentile(x[ok,10:15],95,axis=0).round(4).tolist() if ok.any() else [])
def check(m,tag,seed=42387,n=4096,groups=('field','random')):
    for mode in groups:
        init,x=measure(m,n,seed,mode)
        np.savez_compressed(tag+'-'+mode+'.npz',initial=init,x=x)
        print(json.dumps(dict(tag=tag,mode=mode,seed=seed,**summary(x))),flush=True)
def learn(tag,lam,n,updates,lr=2.5e-5,seed=930217):
    m=net('hfirm32.npz')
    opt=t.optim.Adam(m.parameters(),lr=lr,eps=1e-5,fused=True)
    b=Batch(n,seed,setup=configure('train',lam))
    tic=time.perf_counter()
    for k in range(1,updates+1):
        opt.param_groups[0]['lr']=lr*(.55+.45*math.cos(math.pi*(k-1)/updates))
        stats=train.step(b,m,opt,mini=n*2)
        if k==1 or k%4==0:
            print(json.dumps(dict(tag=tag,update=k,weight=lam,seconds=round(time.perf_counter()-tic,2),n=n,**stats)))
        if k in [updates//2,updates]:
            file=tag+str(k);train.write_policy(file+'.npz',m)
            check(m,file,n=2048)
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):
        if sys.argv[1]=='eval':
            for tag in sys.argv[2:]:check(net(tag+'.npz'),tag+'-hold',174173,8192,('field','random','wide'))
        elif sys.argv[1]=='first':
            check(net('selected.npz'),'base',n=2048)
        else:
            for tag,lam in zip(sys.argv[3::2],sys.argv[4::2]):
                learn(tag,float(lam),int(sys.argv[1]),int(sys.argv[2]))
