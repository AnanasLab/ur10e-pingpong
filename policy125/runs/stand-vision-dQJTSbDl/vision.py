"""Inference only. Numpy RGB, origin top left, own capture time per camera. No robot interface."""
from pathlib import Path
import numpy as np
import cv2 as cv
import torch
from ultralytics import YOLO
from pose import feature,predict,normal
KEYS=('wrist','left','right')
WINDOWS=((92,0,240),(64,0,320),(266,0,320))
SIZES=((424,240),(640,480),(640,480))
# Calibration crop centres in the above fixed windows. Never follow the ground truth.
CENTRES=((127,170),(162,220),(174,179))
def patch(im,idx):
    u,v=CENTRES[idx]
    return im[v-40:v+40,u-64:u+64]
def decode(logit,box,side):
    # Uncrop the foreground probability with a small allowance beyond the predicted box.
    u,v,w,h=box[:4]
    xx,yy=np.arange(side)+.5,np.arange(side)+.5
    field=cv.resize(logit,(side,side),interpolation=cv.INTER_LINEAR)
    prob=1/(1+np.exp(-field.clip(-24,24)))
    return prob*((abs(xx-u)<=w*.5+2)[None,:]&(abs(yy-v)<=h*.5+2)[:,None])
def crop_frames(frames):
    batch=[];keys=[]
    for j,key in enumerate(KEYS):
        if key in frames:
            t,raw=frames[key]
            if raw.shape!=(*SIZES[j][::-1],3) or raw.dtype!=np.uint8:raise ValueError(key+' RGB resolution')
            x,y,s=WINDOWS[j]
            batch.append(raw[y:y+s,x:x+s]);keys.append((j,float(t)))
    return keys,batch
class Reader:
    def __init__(self,weights='vision.pt',device='cpu'):
        self.device=torch.device(device)
        y=YOLO(str(weights))
        if y.names!={0:'ball',1:'rubber'}:raise ValueError(y.names)
        self.model=y.model.to(device).eval().fuse(verbose=False)
        self.half=self.device.type=='cuda'
        if self.half:self.model.half()
    @torch.inference_mode()
    def batch(self,batch):
        rgb=np.stack([cv.resize(x,(384,384),interpolation=cv.INTER_LINEAR) for x in batch])
        data=torch.from_numpy(rgb).to(self.device).permute(0,3,1,2)
        pred,tail=self.model((data.half() if self.half else data.float())/255.)
        proto=tail[-1]; B,C,H,W=proto.shape
        # One ball and one upper rubber per view. Highest confidence per class is unaffected by intra-class NMS.
        confidence,index=pred[:,4:6].max(-1)
        inst=torch.gather(pred.transpose(1,2),1,index[:,:,None].expand(-1,-1,pred.shape[1]))
        masks=(inst[:,:,6:].float()@proto.float().flatten(2)).reshape(B,2,H,W)
        box=torch.cat([inst[:,:,:4].float(),confidence[:,:,None].float()],-1).cpu().numpy()
        box[:,:,:4]*=np.array([len(x)/384 for x in batch])[:,None,None]
        return box,masks.cpu().numpy()
    def read(self,frames,cut=.25,pad=True,pad_cut=.50):
        keys,items=crop_frames(frames)
        if not items:return {}
        boxes,masks=self.batch(items)
        out={}
        for j,(v,stamp) in enumerate(keys):
            x,y,s=WINDOWS[v];b=boxes[j,0];a=boxes[j,1]
            row=dict(exposure_s=stamp,ball=None,mask=None,pad_confidence=float(a[4]))
            if b[4]>=cut:
                row['ball']=dict(u=float(x+b[0]-.5),v=float(y+b[1]-.5),confidence=float(b[4]),
                    edge=bool(min(b[0]-b[2]/2,b[1]-b[3]/2,s-b[0]-b[2]/2,s-b[1]-b[3]/2)<1.5))
            if pad and a[4]>=pad_cut:row['mask']=decode(masks[j,1],a,s)
            out[KEYS[v]]=row
        return out
def infer_pose(masks,weights='pose.npz'):
    """One triplet, tool at arm.json q, no ball. Soft probability images in the three ROIs."""
    m=dict(np.load(weights))
    feats=[]
    for j in m['views']:
        a=masks[j]
        if a is None:return None
        feats.append(feature(a>.5 if m['binary'] else a,WINDOWS[j][:2]))
    x=np.concatenate(feats)[None]
    if not np.isfinite(x).all():return None
    result=predict(x,m)
    return dict(normal_uvn=normal(result)[0],tilt_components_deg=result[0,:2],offset_mm=result[0,2:])
