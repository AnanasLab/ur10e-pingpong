exec(open('analysis/contact_fit.py').read().split('rows=[]')[0])
lags=np.array(json.load(open('plate_lag_v2.json'))['lag_seconds'])
import contextlib,io

out=Path('twin_v2/lateral_1222_edge')
events=np.loadtxt(out/'times.csv',delimiter=',')
for tg in np.unique(events[:,0]):
 d=next(Path('logs').glob('real-179795'+str(int(tg))+'*'));read(d);get()
 obs=rays()
 ev=events[events[:,0]==tg]
 times=ev[:,2];fl=[]
 for j,ti in enumerate(times):
  prev=times[j-1] if j else ti-.24
  start=prev+.027
  rr=[x for x in obs if start<x[0]<ti-.027]
  tt,jj,oo,uu=map(np.asarray,zip(*rr))
  M=np.eye(3)-uu[:,:,None]*uu[:,None,:]
  h=(tt-ti)[:,None]
  def traj(z,h):
   mid=z[3:]+h*np.array([0,0,-9.81/3])
   return z[:3]+h*z[3:]+.5*h*h*([0,0,-9.81]-.12*mid*np.linalg.norm(mid,axis=1,keepdims=True))
  def err(z):return (M@(traj(z,h)-oo)[:,:,None]).reshape(-1)
  z=np.r_[pose(qt(ti))[0]+[0,0,.02],0,0,-2.4]
  for loss,scale in [('soft_l1',.009),('cauchy',.004)]:z=least_squares(err,z,loss=loss,f_scale=scale).x
  h0=prev-ti
  def pos(dt):return traj(z,np.array([[dt]]))[0]
  vs0=(pos(h0+.0001)-pos(h0-.0001))/.0002
  fl.append([*z,*vs0,np.median(np.linalg.norm(err(z).reshape(-1,3),axis=1)),len(rr)])
 np.savez(out/(tag+'.npz'),off=off,B=B,joints=b[:,1:7],bt=bt,times=times,fl=fl,neutral=a['neutral'])
 print(tag,len(fl),np.round(np.median(np.array(fl)[:,9])*1000,2))

