from data import *
import sys
sys.path.insert(0,str(folder.parent))
from truth import read
from projection import project
from scipy.optimize import least_squares
def calibrate(group):
 X=[]
 for item in rows:
  if item['group']!=group:continue
  n=item['session'];b,t,_,_=read(n)
  left=np.load(folder.parent/('boxes-'+n+'.npy'),mmap_mode='r')[:,1,0]
  for r in np.load(folder.parent/('pool-'+n+'.npy')):
   h=t[:,1]-r[0]
   m=(abs(h)<.105)&(left[:,4]>.45)
   h=h[m];p=left[m,:2]-.5+[64,0]
   if len(h)<2:continue
   def pred(x):
    xyz=r[1:4]+np.minimum(x,0)[:,None]*r[10:13]+np.maximum(x,0)[:,None]*r[13:16]
    xyz[:,2]-=np.where(x<0,4.62,5.18)*x*x
    return project(xyz,1)
   q=pred(h);v=(pred(h+.001)-pred(h-.001))/2
   X.extend(np.c_[p-q,v,q])
 X=np.array(X)
 np.save(folder/("res-"+group+".npy"),X)
 def err(z):return (X[:,:2]-z[:2]-z[2]*X[:,2:4]).ravel()
 z=least_squares(err,np.zeros(3),loss='soft_l1',f_scale=1).x
 print(group,len(X),z,'pix',np.percentile(np.linalg.norm(X[:,:2],axis=1),[50,95]),np.percentile(np.linalg.norm(err(z).reshape(-1,2),axis=1),[50,95]))
 for y in [80,120,160,200]:
  mask=abs(X[:,5]-y)<20
  if mask.any():print(y,np.median(err(z).reshape(-1,2)[mask],0))
 return z
if __name__=='__main__':
 np.save(folder/'cam.npy',calibrate('train'));calibrate('val')

