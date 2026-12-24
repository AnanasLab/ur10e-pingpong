import torch as t, time,json,gc
import train,stroke as st
train.ARCH='tiny'
st.configure(6,True)
t.backends.cuda.matmul.allow_tf32=False
def bench(n,mini):
    t.manual_seed(731)
    model=train.net()
    opt=t.optim.Adam(model.parameters(),lr=.00015,eps=1.e-5,fused=True)
    b=train.Batch(n,seed=79086)
    lim=b.env.arm.limit
    initial=lim.clone()
    assert 4.5<=lim.min() and lim.max()<=6 and lim.std()>.4
    b.step(b.obs[:,:6]*0)
    assert t.equal(initial,lim)
    b.env.tick[:8].fill_(624)
    b.step(b.obs[:,:6]*0)
    assert (lim[:8]!=initial[:8]).all() and t.equal(lim[8:],initial[8:])
    train.step(b,model,opt,mini=mini)
    start=time.monotonic()
    for _ in range(3):
        stats=train.step(b,model,opt,mini=mini)
    dur=time.monotonic()-start
    print(json.dumps(dict(n=n,mini=mini,sps=int(n*64*3/dur),max_MiB=t.cuda.max_memory_allocated()//2**20,
                          free_MiB=t.cuda.mem_get_info()[0]//2**20,mean_acc=lim.mean().item(),loss=stats['loss'])),flush=True)
with t.cuda.stream(t.cuda.Stream()):
    for n,mini in [(4096,8192),(8192,16384),(16384,32768),(24576,49152),(12288,49152)]:
        gc.collect()
        t.cuda.empty_cache()
        t.cuda.reset_peak_memory_stats()
        if t.cuda.mem_get_info()[0]//2**20 < 4200+n*.22:continue
        bench(n,mini)
