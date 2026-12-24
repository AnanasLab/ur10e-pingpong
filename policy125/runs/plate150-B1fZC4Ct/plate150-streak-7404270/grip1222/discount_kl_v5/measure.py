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
    ref=None
    for name in sys.argv[1:]:
        net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(name+'.npz').items()})
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        a=w.stats.cpu().numpy().copy()
        assert np.isfinite(a).all() and (a[:,0]==1).all()
        np.save(name+'.longtest.npy',a)
        if ref is None:ref=a
        assert np.array_equal(a[:,[15,24,25]],ref[:,[15,24,25]])
        diff=a[:,1]-ref[:,1]
        print(json.dumps(dict(name=name,n=n,mean=float(a[:,1].mean()),median=float(np.median(a[:,1])),n10=int((a[:,1]>=10).sum()),n25=int((a[:,1]>=25).sum()),n100=int((a[:,1]>=100).sum()),n50=int((a[:,1]>=50).sum()),edge_pct=float(100*a[:,18].sum()/a[:,16].sum()),edge10_pct=float(100*a[:,21].sum()/a[:,22].sum()),edgefirst_pct=float(100*a[:,19].sum()/(a[:,16]>0).sum()),meanExtent_mm=float(1000*a[:,17].sum()/a[:,16].sum()),good_pct=float(a[:,2].sum()/a[:,1].sum()*100),horizon=int((a[:,7]>=4800).sum()),moment=float(np.median(a[:,10])),force=float(np.median(a[:,11])),jerk=float(np.median(a[:,12])),pairedDelta95=float(1.96*diff.std()/n**.5))),flush=True)
run()
