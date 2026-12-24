from pathlib import Path
import sys
sys.path.insert(0,'twin_v2/real_yolo')
from lag import *
from lag import Ballistic as Prior
import lag
folder=w/'calibration'
def run(name):
 b,t,ep,st=read(name)
 is_test=name in sessions
 ref=np.load(w/(('ref-' if is_test else 'pool-')+name+'.npy'))
 boxes=b[:,4:].reshape(-1,3,5).copy()
 boxes[:,1]=np.load(w/('boxes-'+name+'.npy'),mmap_mode='r')[:,1,0]
 b[:,0]+=.00223
 plans={}
 class Cache(Prior):
  def push(self,rays,hit):
   plan=super().push(rays,hit)
   if plan is not None and self.start is not None:
    use=[(t+self.delta[j],j,*o,*u) for t,j,o,u in self.raw_rays if t+self.delta[j]>self.start+.009]
    if use:plans[(plan[2],plan[3])]=(self.start,np.array(use),self.plan[4].copy(),self.feature.copy() if self.feature is not None else np.zeros(1),plan)
   return plan
 lag.Ballistic=Cache
 a,ac=forecast(boxes,b,st,ep)
 if is_test:assert np.allclose(a,np.load(w/('lag-plans-'+name+'-2.npy')),equal_nan=True)
 result=[]
 for row in ref:
  at=row[0];i=np.searchsorted(a[:,0],at-.150,side='right')-1
  tm,stamp,cross,x,y,vx,vy=a[max(0,i)]
  if i<0 or not np.isfinite(stamp) or tm-stamp>.35 or cross-tm<=.07:continue
  start,buf,raw,F,plan=plans[(stamp,cross)]
  assert buf[:,0].max()<=tm+.0001
  result.append((name,row,tm,start,buf,raw,F,plan))
 import pickle
 with open(folder/(name+'.pkl'),'wb') as file:pickle.dump(result,file)
if __name__=='__main__':
 group=sys.argv[1]
 names=[r['session'] for r in rows if (r['group']=='test')==(group=='test')]
 with mp.Pool(5) as pool:pool.map(run,names)
 print('DONE')
