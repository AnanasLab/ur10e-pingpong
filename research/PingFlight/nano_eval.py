"""Saved synthetic RGB clips, closed-loop arm in episode zero. No truth passed to YOLO."""
import sys,os,csv,time
sys.path.insert(0,'common')
from pathlib import Path
from experiment import cv,np
from rig import configure,ctrl,NAMES,P
from sorbonne.model import cameras,RIG
BASE=Path('../PingThree/three')
from score import save
def project(T,pt,key,w,h):
    rig=RIG[key];K=np.array(rig['K']);D=np.array(rig['D'])
    x=(P+pt-T[:3,3])@T[:3,:3]
    n=np.linalg.norm(x);z=x/n
    a=np.cross(z,[0,1,0]);a/=np.linalg.norm(a);b=np.cross(z,a)
    phi=(np.arange(64)*np.pi/32)[:,None]
    out=z+(.020/np.sqrt(n*n-.020**2))*(a*np.cos(phi)+b*np.sin(phi))
    uv=cv.projectPoints(out,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
    uv=(uv+.5)*([w,h]/np.array(rig['size']))
    box=np.r_[uv.min(0),uv.max(0)]
    return box
def collect():
    configure()
    with np.load(BASE/'0.npz') as f:d=dict(f)
    a=d['a'];poses=d['exposures']
    for j,key in enumerate(NAMES):
        for stamp in poses[:,0] if j==0 else d[key][:,0]:
            n=np.searchsorted(poses[:,0],stamp)
            T=cameras(ctrl.poses(ctrl.target(poses[n,1:],.0285)))[key]
            pt=np.array([np.interp(stamp/1000,a[:,0],a[:,i]) for i in (1,2,3)])
            fp=BASE/'frames'/((key+'-' if j else '')+f'{int(stamp):05}.webp')
            im=cv.imread(str(fp));h,w=im.shape[:2]
            b=project(T,pt,key,w,h)
            status='full' if np.all(b[:2]>=0) and np.all(b[2:]<[w,h]) else ('out' if np.any(b[:2]>=[w,h]) or np.any(b[2:]<0) else 'partial')
            yield im,dict(cam=key,ms=int(stamp),status=status,x1=b[0],y1=b[1],x2=b[2],y2=b[3])
def eval_boxes(b,p):
    wh=np.maximum(0.,np.minimum(b[2:],p[2:])-np.maximum(b[:2],p[:2]))
    a=np.prod(wh);iou=a/(np.prod(b[2:]-b[:2])+np.prod(p[2:]-p[:2])-a)
    err=np.linalg.norm((b[2:]+b[:2]-p[2:]-p[:2])*.5)
    return float(iou),float(err)
def run():
    import torch
    torch.set_num_threads(4)
    from ultralytics import YOLO
    path=Path(os.environ.get('NANO','.'))/'yolo11n.pt'
    model=YOLO(str(path))
    assert model.names[32]=='sports ball'
    inp=list(collect())
    crop='--crop' in sys.argv
    def region(item):
        im,r=item
        if not crop:return im,0,0
        # Fixed windows from the projected work area around the neutral tool. No truth at runtime.
        x,y,w={'wrist':(92,0,240),'left':(96,0,288),'right':(296,0,288)}[r['cam']]
        return im[y:y+w,x:x+w].copy(),x,y
    print('n',len(inp),'weight',path,flush=True)
    for key in NAMES:
        print(key,'full',sum(x['status']=='full' and x['cam']==key for _,x in inp),flush=True)
    start=time.time()
    rows=[]
    with torch.inference_mode():
        for k in range(0,len(inp),8):
            chunk=inp[k:k+8]
            out=model.predict([region(o)[0] for o in chunk],device='cpu',classes=[32],imgsz=640,conf=.01,verbose=False,rect=False)
            for (img,r),pred in zip(chunk,out):
                _,x,y=region((img,r))
                b=np.array([r[x] for x in ('x1','y1','x2','y2')])
                if len(pred.boxes):
                    best=pred.boxes.data.cpu().numpy()[0].copy();best[:4]+=np.array([x,y,x,y]);iou,err=eval_boxes(b,best[:4])
                    r.update(conf=float(best[4]),iou=iou,err_px=err,u=float(best[0]+best[2])/2,v=float(best[1]+best[3])/2)
                else:r.update(conf=0.,iou=0.,err_px='',u='',v='')
                rows.append(r)
            if k%160==0:print(k,round(time.time()-start,2),flush=True)
    save('nano_crop_frames.csv' if crop else 'nano_frames.csv',rows)
if __name__=='__main__':run()
