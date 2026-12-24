from cases import *
from feat import features
from ridge import solve
def collect(lead):
 rows=[]
 for f in sorted(Path('data').glob('real*.npz')):
  a=np.load(f);raw=a['raw'];rec=a['rec'];out=a['out']
  for hit in out[1:]:
   at=hit[0]
   if hit[4]>.025 or max(hit[5:7])>.012:continue
   p=rec[rec[:,0]<=at-lead]
   if not len(p):continue
   z=p[-1];r=raw[int(z[9]-z[10]):int(z[9])].copy()
   r[:,3:6]-=a['O']
   w=raw[(abs(raw[:,1]-at)<.033)&(raw[:,2]==0)]
   wx=np.nan
   if len(w):
    w=w[np.argmin(abs(w[:,1]-at))]
    o=w[3:6]-a['O'];u=w[6:]
    if abs(o[2]+(hit[2]-o[1])*u[2]/u[1]-hit[3])<.09:
     wx=o[0]+(hit[2]-o[1])*u[0]/u[1]
   if len(r)==0:continue
   F=features(r[:,1],r[:,2],r[:,3:6],r[:,6:],z[3],z[4:6],z[6:9],z[2])
   rows.append([int(f.name[5:15]),at,hit[1],z[4],wx,z[3]-at,z[3]-z[2],z[2]-z[1],z[3]-z[0],z[6],*F])
 return np.array(rows)
if __name__=='__main__':
 for lead in [150,100,200,250,300,350,400,50,10]:
  a=collect(lead*.001);np.save('data%d.npy'%lead,a)
  print(lead,len(a))
