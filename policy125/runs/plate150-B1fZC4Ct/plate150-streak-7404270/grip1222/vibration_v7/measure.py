from measure_env import *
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
    ref=np.load('ref.npy')
    for name in sys.argv[1:]:
      net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(name+".npz").items()})
      for x,y in [(.4,.8)]:
        assert lib.set_angles(ct.c_float(x),ct.c_float(y))==0
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        a=w.stats.cpu().numpy().copy()
        assert (a[:,0]==1).all() and np.array_equal(a[:,[15,24,25]],ref[:,[15,24,25]])
        d=(a[:,1]>=100)*1.-(ref[:,1]>=100)
        print(json.dumps(dict(policy=name,passive=x,active=y,mean=float(a[:,1].mean()),n10=int((a[:,1]>=10).sum()),n100=int((a[:,1]>=100).sum()),clean100=int(((a[:,1]>=100)&(a[:,23]==0)).sum()),edge65_pct=float(100*a[:,23].sum()/a[:,16].sum()),edge50_pct=float(100*a[:,18].sum()/a[:,16].sum()),good_pct=float(100*a[:,2].sum()/a[:,1].sum()),band=np.median(a[a[:,1]>=10,26:34],0).tolist(),moment_force_jerk=np.median(a[:,10:13],axis=0).tolist())),flush=True)
        np.save(f'{name}-case{x}_{y}.npy',a)
run()
