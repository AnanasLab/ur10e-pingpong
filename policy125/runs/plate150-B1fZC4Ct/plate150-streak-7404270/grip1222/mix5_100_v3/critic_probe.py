from measure_env import *
lib,_=settings()
w=World(lib,8192,False); w.fixed=True
@t.no_grad()
def probe(name):
 net=network(name+'.npz')
 w.reset(8513147);w.first.zero_();w.mem.zero_()
 pred=t.zeros(8192,device='cuda')
 reward=pred.clone()
 def step():
  before=w.heights[:,4].clone()
  y=net(w.x)
  w.advance(y[:,:6].contiguous())
  hit=(before==0)&(w.heights[:,4]>0)
  pred.add_(net(w.x)[:,6]*hit)
  reward.add_(w.transition[:,2]*hit)
 for _ in range(10):step()
 g=t.cuda.CUDAGraph()
 with t.cuda.graph(g):
  for _ in range(10):step()
 for _ in range(32):g.replay()
 mask=w.heights[:,4]>0
 print(name,int(mask.sum()),np.percentile(pred[mask].cpu().numpy(),[10,50,90]),np.median(reward[mask].cpu().numpy()))
probe('start');probe('final')
