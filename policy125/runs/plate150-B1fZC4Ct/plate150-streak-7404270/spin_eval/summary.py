import numpy as np
for file in ['robust','hold','native']:
 a=np.load(file+'.npz')
 for tilt in [0,.5,1,1.4,2,2.75,-1]:
  if file=='hold' and tilt==-1:continue
  if f'0.032-0.0-{tilt}' not in a:continue
  print(file,tilt,end=' ')
  for gain in [.032,.2,.4]:
   b,c=[a[f'{gain}-{k}-{tilt}'][:,1] for k in [0.,.75]]
   print((int(sum(b==10)),int(sum(c==10)),int(sum((b<10)&(c==10))),int(sum((b==10)&(c<10)))),end=' ')
  print()
