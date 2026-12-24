from exact import Task,render_on,wrap
from rig import configure,NAMES,Q,P
from pixels import optics
import numpy as np,cv2 as cv
from pathlib import Path
out=Path('samples');out.mkdir(exist_ok=True)
for pose in ('rim',):
    cams=configure()
    with Task(False,width=.0285,d=25) as task:
        wrap(task);render_on(task,NAMES)
        for j,v in enumerate([[0.,0.,.026],[.006,-.008,.117],[0.,0.,.325],[-.05,-.10,.082],[.05,.07,.086]]):
            task.reset(v)
            im=task.e.scene.capture(task.e.controller.frames,task.e.scene.truth['objects'])
            for k,pix in im.items():
                if k=="wrist" and j>0:continue
                T=cams[k];pt=(P+v-T[:3,3])@T[:3,:3]
                K,d=optics(k)
                print(pose,j,k,cv.projectPoints(pt[None,:],np.zeros(3),np.zeros(3),K,d)[0].ravel().round(1),flush=True)
                cv.imwrite(str(out/f'{pose}-{j}-{k}.png'),pix[:580,120:665,::-1] if k=='left' else pix[:580,635:1180,::-1] if k=='right' else pix[::2,::2,::-1])
