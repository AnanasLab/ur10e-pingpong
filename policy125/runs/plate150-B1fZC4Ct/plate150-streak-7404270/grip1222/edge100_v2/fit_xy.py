exec(open('analysis/contact_fit.py').read().split('def read')[0])
import csv,sys
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
root=Path('twin_v2/lateral_1222_edge')
rows=[]
last=None
for r in csv.DictReader(open(root/'lateral.csv')):
 if r['mode']!='spin':continue
 tag=r['tag']
 if last!=tag:
  a=np.load(root/(tag+'.npz'));off,B=a['off'],a['B'];qt=CubicSpline(a['bt'],a['joints']);last=tag
 at=a['times'][int(r['hit'])]
 loc=np.array([float(r['local_x']),float(r['local_y']),.020])
 def spot(t):
  p,R=pose(qt(t));return p+R@loc
 vel=(spot(at+.005)-spot(at-.005))/.010
 rows.append([*pose(qt(at))[1][:,2],*vel,*[float(r[k]) for k in 'dxin dyin dzin dxreal dyreal dzreal'.split()],int(tag),int(r['interior_ok']),int(r['split']=='test')])
A=np.array(rows);n0=A[:,:3];u=A[:,6:9];v=A[:,9:12];rel=u-A[:,3:6]
fit=(A[:,13]==1)&(A[:,14]==0);test=(A[:,13]==1)&(A[:,14]==1)
def calc(x):
 bx,by,k,keep=x
 n=n0+np.deg2rad([bx,by,0]);n/=np.linalg.norm(n,axis=1)[:,None]
 normal=-1.85*(rel*n).sum(1)[:,None]
 s=rel-n*(n*rel).sum(1)[:,None]
 out=u+n*normal
 spin=np.zeros(3)
 for i in range(len(n)):
  if i==0 or A[i,12]!=A[i-1,12]:spin[:]=0
  # equivalent spin velocity in the tangent plane
  j=-k*(s[i]+spin)
  out[i]+=j
  spin=keep*(spin+1.5*j)
 return (out-v)[:,:2]
x=least_squares(lambda x:calc(x)[fit].ravel(),[-1.2,-.28,.2,.6],bounds=([-4,-4,0,0],[4,4,.4,1]),loss='soft_l1',f_scale=.035).x
_,xx,yy,_,e,w,s,_,_=np.load(sys.argv[1]+'/contact.npy').T
k0=np.median(s[(abs(xx)<.059)&(abs(yy)<.071)&(abs(w-e)<.055)])
for p in [[0,0,k0,1],x,[*x[:2],.35,.46]]:
 e=calc(p)*1000
 for a in [fit,test]: print(p,a.sum(),np.percentile(np.linalg.norm(e[a],axis=1),[50,90]),np.median(e[a],axis=0))

