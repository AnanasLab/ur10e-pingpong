exec(open("twin_v2/legacy_fit.py").read().split("rows=[]")[0])
from backends.stand.servo import register
from plate import SHAPES
from scipy.spatial.transform import Rotation
out=Path('twin_v2')
for d in ds:
 read(d);get()
 if not len(fc):continue
 shift={'6126':.056,'6200':.047,'6313':.056,'6352':.059}[tag]
 det[:,1:4]+=shift;hits+=shift;obs=rays()
 records=[]
 for ti in hits:
  v=impact(ti)
  if v is None:continue
  left=arc(ti,-1)[0];right=arc(ti,1)[0]
  records.append(np.r_[ti,v[0],left,right])
 records=np.array(records)
 T=np.arange(records[0,1]-.12,min(bt[-1],records[-1,1]+.18),.002)
 ball=[]
 for ti in T:
  i=np.argmin(abs(records[:,1]-ti))
  r=records[i];u=ti-r[0]
  ball.append(model(r[2:8] if ti<r[1] else r[8:14],np.array([u]),.12)[0])
 np.savez(out/(tag+'.npz'),q=qt(T),time=T,ball=ball,records=records,off=off,B=B,pre=register(.0391),bt=bt,joints=b[:,1:7])
json.dump(SHAPES,open(out/'shapes.json','w'))
