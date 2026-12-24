from real import *
import align
q=np.load('offline/badq.npy')
T=tool(q);off,basis=attach(Q,FACE,np.eye(3));center=T[:3,3]+T[:3,:3]@off;R=T[:3,:3]@basis
CAMS[0]['T']=pose_camera(ctrl.poses(np.r_[q,ctrl.target(Q,WIDTH)[6]]))['wrist']
ims=[cv.imread('logs/real-1797883791500352797/grip%d.png'%j)[:,:,::-1] for j in range(3)]

import align as candidate
print(candidate.estimate(ims,center,R))
for j,i in enumerate(ims):
 s=candidate.segment(i,j,center,R)
 if s:print(j,[np.round(a.mean(0)-align.OFF[j],1) for a in s])
