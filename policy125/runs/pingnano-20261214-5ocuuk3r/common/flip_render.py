"""Independent replay of the positive roll at 25 frames/s, on the GPU."""
from exact import Task,render_on,wrap
from rig import configure,NAMES,Q
import cv2 as cv, numpy as np
from pathlib import Path
def run():
    configure()
    out=Path("roll");out.mkdir(exist_ok=True)
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,NAMES)
        e=task.e;e.capture_enabled=False
        task.reset([.43,.26,.06]);c=e.controller
        for i in range(32):e.step(Q,.0285)
        ref=task.face()[1].copy()
        q=Q.copy();q[5]+=np.pi
        log=[]
        for j in range(564):
            if j:o=e.step(q,.0285)
            if j%5!=0 and j!=563:continue
            f,r=task.face()
            log.append([j,np.degrees(np.arccos(np.clip(ref[:,2]@r[:,2],-1,1))),*f])
            im=e.scene.capture(c.frames,e.scene.truth['objects'])
            for k,rgb in im.items():
                pic=rgb[60:660,65:785] if k=='left' else rgb[60:660,505:1225] if k=='right' else cv.resize(rgb,(640,360),interpolation=cv.INTER_AREA)
                assert cv.imwrite(str(out/f'{k}-{j:03d}.jpg'),pic[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,92])
        np.savetxt(out/'pose.csv',log,delimiter=',')
        print(log[-1])
if __name__=='__main__':run()
