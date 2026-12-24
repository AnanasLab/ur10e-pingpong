import numpy as np,csv
from pathlib import Path
r=Path("twin_v2/left_v8")
g=np.loadtxt(r/'manual.txt').reshape(-1,2)+[60,0]
a=list(csv.reader(open(r/'grid.csv')))[:len(g)]
b=[];p=[]
for file,i in a:
 with np.load(r/file) as f:b.append(f['b'][int(i)]);p.append(f['pred'][int(i)])
b=np.array(b);p=np.array(p);np.savez(r/'manual.npz',p=p,b=b,g=g)
use=g[:,1]>0
def score(key,q):
 e=np.linalg.norm(q[:,:2]-g,axis=1)
 seen=use&(q[:,4]>0);ok=seen&(e<=10)
 print(key,use.sum(),ok.sum(),(seen&~ok).sum(),np.round(np.percentile(e[ok],[50,95]),2),'miss',np.where(use&~ok)[0])
for key,q in [('recorded',b[:,9:14]),('top1',p[:,0])]:
 q=q.copy();q[q[:,4]<.25,4]=0;score(key,q)
 q[(np.minimum(q[:,2],q[:,3])>33)|(np.linalg.norm(q[:,:2]-[262,126],axis=1)<6),4]=0;score(key+'filtered',q)
x,y,w,h,c=p.transpose(2,0,1)
keep=(w>12)&(w<30)&(h>12)&(h<35)&(x>60)&(x<255)&(y<235)&(abs(w-h)<10)
for th in [.25,.08,.02,.005]:
 v=keep&(c>=th)
 q=p[np.arange(len(p)),(c*v).argmax(1)].copy();q[~v.any(1),4]=0;score(th,q)

