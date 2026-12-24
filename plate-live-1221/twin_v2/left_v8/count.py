from projection import *
w=Path("twin_v2/rgb_v8")
for tag in ['s_*','s_D_-5','s_Y_-5']:
 a=np.vstack([np.load(f)['vision'][1:] for f in w.glob(tag+'.npz')])
 b=a[:,10:15]
 p=project(a[:,1:4],1)-[64,0]
 r=.02*CAMS[1]['K'][0][0]/((a[:,1:4]-np.array(CAMS[1]['T'])[:3,3])@np.array(CAMS[1]['T'])[:3,2])
 valid=np.minimum(p,320-p).min(1)>=r+1.5
 err=np.linalg.norm(p-b[:,:2]+.5,axis=1);mask=valid&(b[:,4]<.25);blk=np.linalg.norm(b[:,:2]-[262,126],axis=1)<6
 print(tag,len(a),mask.sum(),sum(mask&blk),sum(mask&(err<r)),np.percentile(b[mask,4],[10,50,90]),'pos',np.percentile(p[mask], [10,50,90],axis=0))
 if tag=='s_*':
  for j in range(0,240,20):
   t=(p[:,1]>=j)&(p[:,1]<j+20)&valid
   print(j,sum(t),sum(t&mask),sum(t&blk))
