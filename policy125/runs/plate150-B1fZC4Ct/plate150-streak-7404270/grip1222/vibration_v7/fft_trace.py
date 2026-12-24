from fft_env import *
import sys
n=8192
lib,_=settings()
wave=t.empty((n,1125,6),device='cuda')
assert lib.set_wave(ct.c_void_p(wave.data_ptr()))==0
w=World(lib,n,False)
w.fixed=True
net=network('start.npz')
@t.no_grad()
def run():
    def step():
        w.advance(net(w.x)[:,:6].contiguous())
    w.reset(8513147)
    for _ in range(10):step()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g):
        for _ in range(20):step()
    ref=np.load('ref.npy')
    for name in sys.argv[1:]:
      net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(name+".npz").items()})
      for x,y in [(.4,.8)]:
        assert lib.set_angles(ct.c_float(x),ct.c_float(y))==0
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        wave.fill_(float("nan"))
        for i in range(35):g.replay()
        np.save(name+'-wave.npy',wave.cpu().numpy())
        print(name, t.isfinite(wave[:,-1,0]).sum().item())
run()
