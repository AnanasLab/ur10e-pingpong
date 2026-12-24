from diagnose import *
import forecast49,plate_ballistic
saved=Source.read
def ideal(self,t):
 for at,ts,d in saved(self,t):
  row=self.v[self.i-1]
  CAMS[0]['T']=cameras(ctrl.poses(np.r_[row[-6:],ctrl.target(Q,WIDTH)[6]]))['wrist']
  for j in indices:d[j,:2]=project(row[1:4][None],j)[0]-OFF[j]+.5
  yield at,ts,d
Source.read=ideal
p=Path(__file__).parent/'s_Y_-5.npz'
for i in range(2):
 for indices in [[],[1],[2],[0,1,2]]:
  e=np.array(run(p));print(i,indices,len(e),np.round(np.median(e[:,:,0],0),1),np.round(np.median(np.linalg.norm(e,axis=2),0),1))
 forecast49.ShearCorrected.push=plate_ballistic.Ballistic.push
