from stresslib import *
lib,fit=settings()
net=network('status2132gpu.npz').eval()
print(fit)
@t.no_grad()
def run():
 a=np.load('val.npy')
 print(a.shape,a[:,8:11].std(0))
 n=len(a)
 w=World(lib,n,True)
 @t.no_grad()
 def tick():w.advance(net(w.x)[:,:6].contiguous())
 w.reset(2450)
 for _ in range(10):tick()
 graph=t.cuda.CUDAGraph()
 with t.cuda.graph(graph):
  for _ in range(5):tick()
 results={}
 for gain in (.032,.2):
  import stresslib
  stresslib.GAIN=gain
  stresslib.configure()
  lag=56
  for spin in (1,):
   for profile in [0,5,10,15,-10]:
    w.m[:,158]=profile
    b=a.copy()
    b[:,49:52]-=lag
    b[:,8:11]*=spin
    if True:
     b[:,2]=.30;b[:,14]=.88;b[:,40]=.22;b[:,45]=.12
    w.cases.copy_(t.tensor(b,device='cuda',dtype=t.float32))
    w.reset(2450)
    for _ in range(144):graph.replay()
    r=w.stats.cpu().numpy().copy()
    assert r[:,0].all()
    key=f'{gain}-{spin}-{profile}'
    print(key,np.round([r[:,1].mean(),(r[:,1]>=5).mean(),(r[:,1]>=10).mean(),r[:,2].mean(),np.median(r[:,9])],3))
    results[key]=r
 np.savez('stress'+__import__('sys').argv[1]+'.npz',**results)
run()
