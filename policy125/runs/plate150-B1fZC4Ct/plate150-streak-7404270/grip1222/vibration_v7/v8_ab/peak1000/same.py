from fft_env import *
import sys
cap=int(sys.argv[1]);n=8192 if cap==100 else 8192
lib,_=settings()
wave=t.empty((n,100+10*(cap+4)),device='cuda')
assert lib.set_wave(ct.c_void_p(wave.data_ptr()))==0
w=World(lib,n,False)
w.fixed=True
net=network('free_best.npz')
@t.no_grad()
def run():
    def step():
        w.advance(net(w.x)[:,:6].contiguous())
    w.reset(8513147)
    for _ in range(10):step()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g):
        for _ in range(20):step()
    import itertools
    ref=np.load('ref.npy')[:n]
    assert lib.set_angles(ct.c_float(.4),ct.c_float(.8))==0
    window=t.hann_window(1000,device='cuda',periodic=False)[None,:,None]
    ms,gain,freq,width=90,100,6.15,1
    for tag in ["free_best"]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(tag+".npz").items()})
        alt=0
        st=time.time()
        b=1/(1+np.tan(np.pi*width/125))
        a=-2*b*np.cos(2*np.pi*freq/125)
        r=gain/100
        c=np.array([b,a,b,a,2*b-1,(ms-80)/45,r,np.sqrt(r) if alt else r,0],dtype='f')
        if not freq:c[:5]=[1,0,0,0,0]
        assert lib.set_cfg(ct.c_void_p(c.ctypes.data))==0
        wave.zero_()
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250 if cap==100 else 3100):
            g.replay()
            if i%100==99 and w.stats[:,0].min().item()==1:break
        x=w.stats.cpu().numpy()
        assert (x[:,0]==1).all() and np.array_equal(x[:,[15,24,25]],ref[:,[15,24,25]]) and np.isfinite(x).all()
        np.savez('same%d.npz'%cap,x=x[:1000],w=wave[:1000].cpu().numpy())
        print(cap,x[:,1].mean(),(x[:,1]>=cap).sum(),(ref[:,1]!=np.minimum(x[:,1],100)).sum(),time.time()-st)
run()
