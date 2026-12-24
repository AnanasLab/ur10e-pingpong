import sys
sys.path.append('twin_v2/j2_until')
from pipe49 import *
from vision import Reader,WINDOWS
from fusion import Tracker,view,ray,CAMS
import cv2 as cv
from vision49_j2.camera import Mixed
net=Mixed()
maps=[]
for j,(o,y,w) in enumerate(WINDOWS):
 K=np.array(CAMS[j]['K'])
 grid=np.mgrid[0:w,o:w+o][::-1].transpose(1,2,0).copy().astype('f')
 uv=cv.undistortPoints(grid.reshape(-1,1,2),K,np.array(CAMS[j]['D']),P=K).reshape(w,w,2)-[o-16,-16]
 maps.append(uv.astype('f'))
def detect(f,c):
 while True:
  imgs=[cv.remap(im,m,None,cv.INTER_LINEAR) for im,m in zip(read(f,3*352*352*3,'B').reshape(3,352,352,3),maps)]
  c.sendall(net.boxes(imgs).astype('d').tobytes())
serve('det',detect)
