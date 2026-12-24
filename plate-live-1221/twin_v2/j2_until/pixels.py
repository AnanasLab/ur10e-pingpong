from diagnose import *
import plate_ballistic as pb,forecast49
v=np.load(Path(__file__).parent/'s_Y_-5.npz')['vision'][:1500]
for j in range(3):
 d=v[:,5+j*5:10+j*5]
 good=(d[:,4]>.25)&(d[:,0]>d[:,2]/2+2)&(d[:,1]>d[:,3]/2+2)&(d[:,1]<(240 if not j else 320)-d[:,3]/2-2)
 xy=[]
 for row in v:
  if not j:CAMS[0]['T']=cameras(ctrl.poses(np.r_[row[-6:],ctrl.target(Q,WIDTH)[6]]))['wrist']
  xy.append(project(row[1:4][None],j)[0]-OFF[j])
 for dt in range(3):
  err=d[:,:2]-.5-np.roll(xy,dt,0)
  print(j,dt,good.sum(),np.median(err[good],0),np.percentile(np.linalg.norm(err[good],axis=1),[50,95]))
def basic(self,rays,hit):return pb.Ballistic.push(self,rays,hit)
forecast49.ShearCorrected.push=basic
for name in ['s_Y_-5','s_Y_-6','s_X_+0']:
 e=run(Path(__file__).parent/(name+'.npz'));print(name,'no shear',np.median(e,0)[:,0])
