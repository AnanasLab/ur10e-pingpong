from cases import *
from feat import features
def data(lead):
 F=[];E=[];T=[]
 for tag,h,z,r in cases(lead):
  if abs(h[0]-z[3])>.04 or len(r)<5:continue
  F.append(features(r[:,1],r[:,2],r[:,3:6],r[:,6:],z[3],z[4:6],z[6:9],z[2]))
  E.append(h[1]-z[4]);T.append(tag)
 return np.array(F),np.array(E),np.array(T)
def solve(x,y,l=10):
 w=np.ones(len(x))
 for i in range(4):
  b=np.linalg.solve((x.T*w)@x+np.eye(x.shape[1])*l,x.T@(w*y))
  w=1/np.sqrt(1+((y-x@b)/.014)**2)
 return b
if __name__=='__main__':
 x,y,t=data(.15)
 for n in [7,47,50,74,80]:
  X=x[:,:n];e=y.copy()
  for tag in set(t):
   k=t==tag
   e[k]-=X[k]@solve(X[~k],y[~k])
  print(n,stats(e),stats(e[t>='4889']),np.round(e[t=='6039'][-1]*1000))
 print((solve(x,y)*1000).round(2))
