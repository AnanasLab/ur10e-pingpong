import os,sys,cv2,numpy as np
from vision import Reader,WINDOWS,infer_pose,decode
r=Reader('/det/vision.pt','cuda')
ims=[cv2.imread('zero%d.png'%j)[:,:,::-1] for j in range(3)]
x=r.read(dict(zip(('wrist','left','right'),[(1,a) for a in ims])),pad=True)
print([(k,v['ball'],v['pad_confidence']) for k,v in x.items()])
