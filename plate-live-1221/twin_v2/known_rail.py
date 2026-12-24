from relative_plate import *
rng=np.random.default_rng(625)
errors=[]
with np.load(Path(__file__).with_name('rail_refs.npz')) as refs:
 for i in range(120):
  tag=['6126','6200','6313'][i%3]
  ims=[None]
  x=rng.uniform(-.005,.005,3)
  R=Rotation.from_rotvec(np.deg2rad(rng.uniform(-2.5,2.5,3))).as_matrix()
  for j in (1,2):
   off=[64 if j==1 else 266,0]
   p=corners(j)
   H=cv.getPerspectiveTransform((project(CENTER+p,j)-off).astype('f'),(project(CENTER+x+p@R.T,j)-off).astype('f'))
   im=cv.warpPerspective(refs[tag+str(j)],H,(320,320))
   ims.append(np.clip(im.astype(float)*rng.uniform(.9,1.05)+rng.normal(0,2,im.shape),0,255).astype('uint8'))
  try:n=correct_normal(ims,np.eye(3))[:,2]
  except RuntimeError:continue
  errors.append(np.rad2deg(np.arccos(np.clip(n@R[:,2],-1,1))))
print(len(errors),np.percentile(errors,[50,90,95,100]))

