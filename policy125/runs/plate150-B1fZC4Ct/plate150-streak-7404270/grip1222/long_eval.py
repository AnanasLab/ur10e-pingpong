import sys
from hostenv import *
t.set_num_threads(1)
lib,fit=configure()
label=sys.argv[1]
net=network(label+'.npz').eval()
cap=int(sys.argv[2])
mode=int(sys.argv[3])
lib.options(mode,cap)
w=World(lib,100,True)
w.cases[:,2]=.30
w.reset(12773)
with t.no_grad():
 for it in range(cap*75+1000):
  live=w.stats[:,0]==0
  if not live.any():break
  w.action[live]=net(w.x[live])[:,:6]
  w.advance(w.action)
  if it%3000==0:print(label,mode,it,int(live.sum()),flush=True)
 a=w.stats.numpy()
 np.save('long-'+label+'-'+str(mode)+'-'+str(cap)+'.npy',a)
 print(label,mode,'timeout',sum(a[:,23]==0),'median',np.median(a[:,1]),'mean',a[:,1].mean(),'max',a[:,1].max(),'survive',[(k,int(sum(a[:,1]>=k))) for k in (1,5,10,20,50,100,200,500,1000)],flush=True)

