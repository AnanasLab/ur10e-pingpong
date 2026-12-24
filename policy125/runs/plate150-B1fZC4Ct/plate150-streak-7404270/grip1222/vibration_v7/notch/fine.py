from fft_env import *
import sys
n=8192
lib,_=settings()
wave=t.empty((n,1125,6),device='cuda')
assert lib.set_wave(ct.c_void_p(wave.data_ptr()))==0
w=World(lib,n,False)
w.fixed=True
net=network('final.npz')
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
    ref=np.load("final-case0.4_0.8.npy")
    assert lib.set_angles(ct.c_float(.4),ct.c_float(.8))==0
    window=t.hann_window(1000,device='cuda',periodic=False)[None,:,None]
    for alt in [0]:
     for ms,gain in itertools.product([70,73,75,77,80,83],[100]):
      if alt and gain==100:continue
      for freq,width in [(0,0),(6.15,.5),(6.15,1),(6.15,1.5),(6.15,2),(6.15,2.25),(6,2),(5.9,2.25)]:
        tag=f"{alt}_{ms}_{gain}_{freq}_{width}"
        if Path(tag+".npy").exists():continue
        st=time.time()
        b=1/(1+np.tan(np.pi*width/125))
        a=-2*b*np.cos(2*np.pi*freq/125)
        r=gain/100
        c=np.array([b,a,b,a,2*b-1,(ms-80)/45,r,np.sqrt(r) if alt else r,0],dtype='f')
        if not freq:c[:5]=[1,0,0,0,0]
        assert lib.set_cfg(ct.c_void_p(c.ctypes.data))==0
        wave.fill_(float("nan"))
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        x=w.stats.cpu().numpy()
        assert (x[:,0]==1).all() and np.array_equal(x[:,[15,24,25]],ref[:,[15,24,25]]) and np.isfinite(x).all()
        y=wave[:,125:]
        p=t.fft.rfft((y-y.mean(1,keepdim=True))*window,dim=1).abs().square()*(2/(1000*window.square().sum()))
        cols=[]
        for lo,hi in [(40,64),(44,52),(58,64),(65,120),(12,21)]:
            z=p[:,lo:hi+1].sum(1)
            cols.extend([z[:,0],z[:,1],z[:,2:5].sum(1),z[:,5]])
        out=np.column_stack((x,t.stack(cols,1).sqrt().cpu().numpy()))
        np.save(tag+'.npy',out)
        if tag=="0_80_100_0_0":print("baseline mismatch",sum(x[:,1]!=ref[:,1]))
        print(tag,round(time.time()-st,1),x[:,1].mean(),sum(x[:,1]==100),np.nanmedian(out[:,39]),flush=True)
run()
