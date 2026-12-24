from relative_plate import *
for tag in ['6126','6164','6200','6233','6313','6352']:
 a=np.load('twin_v2/im'+tag+'.npz');ims=[a[str(j)] for j in range(3)]
 for anchor in ['6126','6200','6313']:
  r=register(ims,np.load('twin_v2/im'+anchor+'.npz'))
  if r:
   p,B,e=r;print(tag,anchor,((p-CENTER)*1000).round(2),(B[:,2]*57.3)[:2].round(2),round(e,2))
