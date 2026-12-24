import numpy as np
from pathlib import Path
work=Path(__file__).parent
a=np.load(work/'cal.npy')
assert len(a)==1557
out=[]
for j in range(3):
 r=a[(a[:,0]==j)&(a[:,5]>.25)]
 r=r[(r[:,2]>r[:,4]*.5+2)&(r[:,2]+r[:,4]*.5+2<(320 if j else 240))]
 e=r[:,1:3]-r[:,6:8]
 A=np.c_[np.ones(len(e)),(r[:,2]-100)/100]
 c=np.array([np.median(e,axis=0),[0.,0.]])
 for _ in range(10):
  w=1/(1+(np.linalg.norm(e-A@c,axis=1)/1.5)**2)
  c=np.linalg.solve((A.T*w)@A+np.diag([0.,30.]),(A.T*w)@e)
 out.append(c)
 print(j,len(e),np.round(c,3))
np.save(work/'bias.npy',out)
