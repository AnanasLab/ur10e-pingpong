"""Local contour tracker for a ball in rolling contact. Positions in mm.
No render masks, panel colors or ground-truth center passed to the estimator.
Input images: undistorted BGR 424 x 240; intrinsics and nominal mount known.
"""
from geom import *
import cv2 as cv,time,csv
cv.setNumThreads(1)
cams=[c0,c1,mount(20),mount(30,0,40)]
class Tracker:
 def __init__(self,c,radius=105.):
  self.radius=radius;self.base=tip-c[:3,3];self.c=c
  _,u=outline(c,radius=radius,n=320)
  n=np.roll(u,1,axis=0)-np.roll(u,-1,axis=0)
  n=n[:,::-1]*[1,-1]; n/=np.linalg.norm(n,axis=1)[:,None]
  # Search across the nominal silhouette along the local outward normal.
  self.u=u;self.n=n
  self.offset=np.arange(-10,10.1,.5)
  a=u[:,None,:]+self.offset[None,:,None]*n[:,None,:]
  self.good=((a>[2,2])&(a<[421,237])).all(axis=-1)
  self.xmap,self.ymap=cv.convertMaps(a.astype('float32'),None,cv.CV_16SC2)
  self.mat=np.linalg.inv(K).T@c[:3,:3].T
 def locate(self,im):
  s=cv.remap(im,self.xmap,self.ymap,cv.INTER_LINEAR).astype('float32')
  g=s[:,4:]-s[:,:-4];energy=np.sqrt(np.sum(g*g,axis=2))
  energy[~(self.good[:,4:]&self.good[:,:-4])]=0.
  ix=energy.argmax(axis=1)
  good=(ix>=2)&(ix<energy.shape[1]-2)&(energy.max(1)>20.)
  jj=ix[good]
  if len(jj)<25:return np.array([np.nan,np.nan]),0
  rg=jj[:,None]+np.arange(-2,3)[None,:]
  ew=energy[np.flatnonzero(good)[:,None],rg]
  # centroid of the strongest derivative peak, followed by robust tangent fit
  shift=np.sum(ew*self.offset[rg+2],axis=1)/np.sum(ew,axis=1)
  pts=self.u[good]+shift[:,None]*self.n[good]
  rays=np.column_stack([pts,np.ones(len(pts))])@self.mat
  rays/=np.linalg.norm(rays,axis=1)[:,None]
  xy=np.zeros(2)
  for width in (6.,3.,1.5,.9,.7,.7,.7,.7):
   z=np.sqrt(max(1,self.radius**2-xy@xy))
   b=self.base+np.r_[xy,z]@R
   v=b-(rays@b)[:,None]*rays
   dist=np.linalg.norm(v,axis=1)
   err=dist-self.radius
   j=(v/dist[:,None])@(R[:2]-xy[:,None]/z*R[2]).T
   w=1/(1+(err/width)**2)
   xy-=np.linalg.solve((j.T*w)@j+1e-5*np.eye(2),(j.T*w)@err)
  return xy,int((abs(err)<1.5).sum())
def test(mode,config,records):
 c=cams[mode].copy();rho=105.;noise=config!='basic'
 if config=='radius':rho+=1
 if config=='pitch': c[:3,:3]=c[:3,:3]@Rotation.from_rotvec([.2*np.pi/180,0,0]).as_matrix()
 track=Tracker(c,rho)
 rr=[]
 for i,r in enumerate(records):
  im=cv.imread(str(root/'cal'/('%03d_%d.png'%(i,mode))))
  if noise:
   rng=np.random.default_rng(i+1438)
   im=cv.GaussianBlur(im,(5,5),.85)
   im=np.clip(im.astype(float)+rng.normal(0,4,im.shape),0,255).astype('uint8')
  im=cv.cvtColor(cv.cvtColor(im,cv.COLOR_BGR2YUV_YUY2),cv.COLOR_YUV2BGR_YUY2)
  t=time.perf_counter();xy,num=track.locate(im);ms=(time.perf_counter()-t)*1e3
  err=xy-r['xy'];rr.append([mode,config,i,*r['xy'],*xy,*err,np.linalg.norm(err),num,ms])
 s=np.array([r[7:] for r in rr])
 print(mode,config,'med,p95,max',np.round(np.percentile(s[:,2],[50,95,100]),3),'RMS_xy',np.sqrt(np.mean(s[:,:2]**2,axis=0)).round(3),'bias',s[:,:2].mean(0).round(3),'inliers',int(np.median(s[:,3])),'ms',round(np.median(s[:,4]),3),flush=True)
 return rr
if __name__=='__main__':
 records=json.load(open(root/'cases.json'))['frames']
 with open(root/'detections.csv','w') as f:
  w=csv.writer(f);w.writerow(['camera','test','i','x_mm','y_mm','est_x','est_y','err_x','err_y','distance_error_mm','inliers','tracker_ms'])
  for mode in range(4):
   if not (root/'cal'/('095_%d.png'%mode)).is_file():continue
   for config in ('basic','blur','radius','pitch'):w.writerows(test(mode,config,records))
