"""Winter Env with stock calibrated renderer and project camera modes."""
import types,sys,os
from plate import *
import models,cv2 as cv
from task import Task
from rig import ctrl,NAMES
from sensor import render_on
from experiment import lens
import native_size
SIZES=[(424,240),(640,480),(640,480)]
WINS=((92,0,240),(64,0,320),(266,0,320))
orig=models.solids
def visuals():
    for item in orig():
        if item[0] in ('white','ink'):yield item
    for name,mass_mesh,w,c,r in parts():
        yield name,mass_mesh,c,r
class Sight:
    def __init__(self):
        sys.modules['simworker']=types.SimpleNamespace(NAMES=NAMES,SIZES=SIZES,lens=lens)
        native_size.configure_mode('low')
        setpose()
        models.solids=visuals
        self.t=Task(False,width=WIDTH)
        render_on(self.t,NAMES)
        self.scene=self.t.e.scene
        self.links=ctrl.poses(ctrl.target(np.load('qwin.npy'),WIDTH))
        from sorbonne.model import cameras,RIG
        self.cam=[dict(T=cameras(self.links)[k].tolist(),K=RIG[k]['K'],D=RIG[k]['D']) for k in NAMES]
        Path('K60.json').write_text(json.dumps(self.cam))
    def read(self,x,R,b,links=None):
        obj=self.scene.truth['objects']
        obj['racket']['pose'][:3,:3]=R
        obj['racket']['pose'][:3,3]=x
        obj['ball']['pose'][:3,3]=b
        ims=self.scene.capture(self.links if links is None else links,obj)
        return [ims[k] for k in NAMES]
    def close(self):self.t.close()
if __name__=='__main__':
    s=Sight()
    try:
        imgs=s.read(FACE,np.eye(3),FACE+[0,0,.32])
        for i,img in enumerate(imgs):
            print(i,img.shape);cv.imwrite(f'zero{i}.png',img[:,:,::-1])
    finally:s.close()
