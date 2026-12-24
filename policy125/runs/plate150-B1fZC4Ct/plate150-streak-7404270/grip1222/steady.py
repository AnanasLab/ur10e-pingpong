from steadyenv import *
import sys
t.set_num_threads(1)
lib,fit=configure()
label=sys.argv[1];mode=int(sys.argv[2]);cap=int(sys.argv[3])
net=network(label+'.npz').eval()
lib.options(mode,cap)
w=World(lib,100,True)
w.cases[:,2]=.30
w.reset(12773)
z=np.zeros((2,100),'f')
path='steady-%s-%d-%d'%(label,mode,cap)
with t.inference_mode():
 for i in range(75*cap+1100):
  live=w.stats[:,0]==0
  if i%10000==0 or not live.any():
   lib.current(ct.c_void_p(w.S.data_ptr()),100,ct.c_void_p(z.ctypes.data))
   np.savez('tmp-'+path+'.npz',stats=w.stats.numpy(),counts=z)
   import os
   os.replace('tmp-'+path+'.npz',path+'.npz')
   print(i,int(live.sum()),int(z[0].max()),np.median(z[0]),flush=True)
   if not live.any():break
  w.action[live]=net(w.x[live])[:,:6]
  w.advance(w.action)

