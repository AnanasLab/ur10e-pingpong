from audit_env import *
import sys
cap=int(sys.argv[1]);n=8192 if cap==100 else 1000
lib,_=settings()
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
    for tag in sys.argv[2:]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(tag+".npz").items()})
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250 if cap==100 else 3100):
            g.replay()
            if i%100==99 and w.stats[:,0].min().item()==1:break
        x=w.stats.cpu().numpy()
        assert (x[:,0]==1).all() and np.array_equal(x[:,[15,24,25]],ref[:,[15,24,25]]) and np.isfinite(x).all()
        np.save(tag+"-audit.npy",x)
        print(tag,x[:,1].mean())
run()
