from first_xy_env import *
import sys
n=8192
lib,_=settings()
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
    ref=None
    for name in sys.argv[1:]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(name+'.npz').items()})
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        a=w.stats.cpu().numpy().copy()
        assert np.isfinite(a).all() and (a[:,0]==1).all()
        np.save(name+'.xy.npy',a)
        if ref is None:ref=a
        assert np.array_equal(a[:,[15,24,25]],ref[:,[15,24,25]])
        diff=a[:,1]-ref[:,1]
run()
