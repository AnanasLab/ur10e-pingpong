from measure_env import *
import sys
n=8192
lib,_=settings()
w=World(lib,n,False)
w.fixed=True
net=network('best.npz')
@t.no_grad()
def run():
    def step():
        w.advance(net(w.x)[:,:6].contiguous())
    w.reset(8513147)
    for _ in range(10):step()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g):
        for _ in range(20):step()
    ref=np.load('best.longtest.npy')
    for x,y in [(.4,.8),(0,0),(.4,0),(0,.8),(.4,.5),(0,.5)]:
        assert lib.set_angles(ct.c_float(x),ct.c_float(y))==0
        w.reset(8513147);w.first.zero_();w.mem.zero_()
        for i in range(250):g.replay()
        a=w.stats.cpu().numpy().copy()
        assert (a[:,0]==1).all() and np.array_equal(a[:,[15,24,25]],ref[:,[15,24,25]])
        d=(a[:,1]>=100)*1.-(ref[:,1]>=100)
        print(x,y,a[:,1].mean(),sum(a[:,1]>=10),sum(a[:,1]>=100),100*d.mean(),196*d.std()/n**.5,flush=True)
        np.save(f'case{x}_{y}.npy',a)
run()
