from cudaenv import *
lib,fit=settings()
net=network('status2132gpu.npz').eval()
print(fit)
@t.no_grad()
def run():
 a=np.load('test_cases.npy')
 print(a.shape,a[:,8:11].std(0))
 n=len(a)
 w=World(lib,n,True)
 axes=w.m[:,30:48].reshape(-1,6,3)
 origins=w.m[:,12:30].reshape(-1,6,3)
 J=t.cat([t.linalg.cross(axes,-origins),axes],dim=-1).transpose(1,2)
 inv=t.linalg.pinv(J)[w.cases[:,0].long(),:,3:5]
 accum=t.zeros((n,2),device='cuda')
 corr=t.zeros((n,6),device='cuda')
 count=t.zeros((n,1),device='cuda')
 @t.no_grad()
 def tick():
  count.add_((w.x[:,307:308]!=0).float())
  vel=w.x[:,310:312]*.25
  angle=t.stack([vel[:,1],-vel[:,0]],1)/4.7

  accum.add_(t.where((count>=5)&(count<10),angle*.2,0.))
  mag=accum.square().sum(1,keepdim=True)
  corr.copy_((inv@accum.unsqueeze(2)).squeeze(2)*(mag/(mag+.022**2)))
  w.advance((net(w.x)[:,:6]+corr*w.m[0,158]).contiguous())
 w.reset(81701)
 for _ in range(10):tick()
 graph=t.cuda.CUDAGraph()
 with t.cuda.graph(graph):
  for _ in range(5):tick()
 results={}
 for gain in (.032,.2,.4):
  import cudaenv
  cudaenv.GAIN=gain
  cudaenv.configure()
  lag=56
  for spin in (0.,.75):
   w.m[:,158]=spin
   for profile in [0,.5,1,1.4,2,2.75]:
    angle=profile*np.pi/180
    rng=np.random.default_rng(8935)
    phi=rng.uniform(-np.pi,np.pi,288)
    u=np.stack([np.cos(phi),np.sin(phi),np.zeros_like(phi)],1)
    z=np.zeros_like(phi);x,y=u[:,:2].T
    K=np.array([[z,z,y],[z,z,-x],[-y,x,z]]).transpose(2,0,1)
    R=np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)
    if profile<0:w.m.copy_(t.tensor(np.load('mounts.npy'),device='cuda',dtype=t.float32))
    else:w.m[:,51:60]=t.tensor(R.reshape(-1,9),device='cuda',dtype=t.float32)
    w.m[:,158]=spin
    b=a.copy()
    b[:,49:52]-=lag
    accum.zero_();corr.zero_();count.zero_()
    if True:
     b[:,2]=.30;b[:,14]=.88;b[:,40]=.22;b[:,45]=.12
    w.cases.copy_(t.tensor(b,device='cuda',dtype=t.float32))
    w.reset(81701)
    for _ in range(144):graph.replay()
    r=w.stats.cpu().numpy().copy()
    assert r[:,0].all()
    key=f'{gain}-{spin}-{profile}'
    print(key,np.round([r[:,1].mean(),(r[:,1]>=5).mean(),(r[:,1]>=10).mean(),r[:,2].mean(),np.median(r[:,9])],3))
    results[key]=r
 np.savez('hold.npz',**results)
run()
