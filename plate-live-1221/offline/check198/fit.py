exec(open('offline/check198/ray.py').read().split('for t in hits[-7:]')[0])
from scipy.optimize import least_squares
for tt in hits[-6:]:
 data=[]
 for j in [1,2]:
  for r in det[(abs(det[:,1+j]-tt)<.20)&(det[:,8+j*5]>.5)]:
   o,u=ray(j,r[4+5*j:6+5*j]-.5+OFF[j]);data.append((r[1+j]-tt,o,u))
 ts,o,u=map(np.array,zip(*data))
 def residual(x):
  t=(ts-x[0])[:,None];pred=x[1:4]+t*np.where(t<0,x[4:7],x[7:10])-[0,0,4.905]*t*t
  return (np.cross(pred-o,u)*1000).flatten()
 result=least_squares(residual,np.r_[0,pose(tt)[0]+[0,0,.02],0,0,-2.4,0,0,2.4],loss='soft_l1',f_scale=2)
 x=result.x;t=tt+x[0];C,R=pose(t)
 print(round(t,3),'local mm',((x[1:4]-C)@R*1000).round(1),'in/out',x[4:].round(2),'X world,b at strike, b goal',(x[1]*1000).round(),round(C[0]*1000),round((fc[np.argmin(abs(fc[:,0]-t+.15)),4]+.1)*1000))
