from measure_env import *
lib,_=settings()
w=World(lib,8192,False); w.fixed=True
a,b=network('start.npz'),network('final.npz')
@t.no_grad()
def run():
 mask=t.zeros((1,100),device='cuda')
 def step():
  use_a=((w.heights*mask).sum(1,keepdim=True)==0)
  w.advance(t.where(use_a,a(w.x)[:,:6],b(w.x)[:,:6]).contiguous())
 w.reset(8513147)
 for _ in range(10):step()
 g=t.cuda.CUDAGraph()
 with t.cuda.graph(g):
  for _ in range(20):step()
 for first,last in [('start','final'),('final','start')]:
  for net,name in [(a,first),(b,last)]:net.load_state_dict({k:t.from_numpy(v) for k,v in np.load(name+'.npz').items()})
  for k in (1,5):
   mask.zero_();mask[:,k-1]=1
   w.reset(8513147);w.first.zero_();w.mem.zero_()
   for _ in range(250):g.replay()
   d=w.stats.cpu().numpy()
   assert (d[:,0]==1).all()
   print(first,k,last,d[:,1].mean(),[(d[:,1]>=i).sum().item() for i in [1,5,10,100]],flush=True)
   np.save('swap_'+first+str(k)+'.npy',d)
run()
