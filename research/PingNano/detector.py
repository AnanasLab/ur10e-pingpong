"""3 x RGB frames -> timestamped centres in pixels, in the orientation of the Sorbonne Lab rig."""
from pathlib import Path
import numpy as np
from ultralytics import YOLO
KEYS=('wrist','left','right')
WINDOWS=((92,0,240),(64,0,320),(266,0,320))
class PingDetector:
    def __init__(self,weights=Path(__file__).with_name('best.pt'),device=0,threshold=.25):
        self.model=YOLO(str(weights))
        self.device=device;self.threshold=threshold
        if self.model.names!={0:'ping_pong_ball'}:raise ValueError(self.model.names)
    def predict(self,frames):
        boxes=[];inputs=[];positions=[]
        for j,key in enumerate(KEYS):
            if key not in frames:continue
            stamp,rgb=frames[key]
            if rgb.shape!=((240,424,3) if j==0 else (480,640,3)) or rgb.dtype!=np.uint8:
                raise ValueError(f'{key} needs oriented RGB uint8 at its calibrated size')
            x,y,s=WINDOWS[j]
            inputs.append(rgb[y:y+s,x:x+s,::-1].copy());positions.append((key,stamp,x,y,s))
        if not inputs:return []
        out=self.model.predict(inputs,device=self.device,half=str(self.device)!='cpu',verbose=False,rect=False,imgsz=320,conf=self.threshold)
        for r,(key,t,x,y,s) in zip(out,positions):
            if not len(r.boxes):continue
            a,b,c,d,conf,cls=r.boxes.data[0].detach().cpu().numpy()
            boxes.append(dict(camera=key,exposure_s=float(t),u=float(x+(a+c)*.5-.5),v=float(y+(b+d)*.5-.5),
                       confidence=float(conf),touches_edge=bool(min(a,b,s-c,s-d)<1.5)))
        return boxes
