from steadyenv import *
import sys
t.set_num_threads(1)
lib,_=configure()
label=sys.argv[1];ms=int(sys.argv[2]);alt=int(sys.argv[3])
net=network(label+'.npz').eval()
lib.options(ms*256+128*alt,1000)
w=World(lib,400,True);w.cases[:,2]=.30;w.reset(12773)
with t.inference_mode():
 for i in range(76000):
  live=w.stats[:,0]==0
  if not live.any():break
  w.action[live]=net(w.x[live])[:,:6]
  w.advance(w.action)
 s=w.stats.numpy()
 assert s[:,0].all()
 np.savez(f'long-{label}-{ms}-{alt}.npz',s=s,h=w.heights.numpy())
 print(label,ms,alt,np.median(s[:,1]),*(int((s[:,1]>=k).sum()) for k in (10,100,1000)),int((w.heights.min(1).values>=.25).sum()),*np.median(s[:,10:13],axis=0).round(2),flush=True)
