"""Tracking and segmentation diagnostics on held-out trajectories and calibration samples."""
import argparse, json, time, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,cv2 as cv,torch
from vision import Reader,decode,patch,WINDOWS
from pose import feature,target
cv.setNumThreads(1)
def records(pilot=False):
    rows=[]
    for f in sorted(Path('.').glob('synth-*.jsonl')):
        for s in f.read_text().splitlines():
            r=json.loads(s)
            if r['split'] in ('train','calib') and not r['empty']:continue
            if pilot and (not r['empty'] or r['split'] not in ('train','val','calib') or (r['split']=='train' and r['id']>=700)):continue
            rows.append(r)
    return sorted(rows,key=lambda r:(r['id'],r['frame']))
def get(r):
    prefix=r['key'];split=r['split']
    a=[];b=[]
    for j in range(3):
        im=cv.imread(f'data/images/{split}/{prefix}_{j}.jpg')[:,:,::-1]
        gt=cv.imread(f'data/masks/{split}/{prefix}_{j}.png',0)
        assert im.shape[:2]==gt.shape
        a.append(im);b.append(gt)
    return a,b
def iou(a,b):
    return float((a&b).sum())/max(1,(a|b).sum())
def process(item):
    r,ins,labels,boxes,logits,folder=item
    pic=[];crops=[];feat=[];stats=[]
    viz=(r['id'] in (2120,2121,2124,2129,2140,2199,2200,2323,2381,2400,2520,2580,2712,2721) and r['frame']<4) or r['id'] in (2713,2717)
    for j,(im,gt,box,logit) in enumerate(zip(ins,labels,boxes,logits)):
        x,y,s=r['views'][j][:3]
        assert (x,y,s)==WINDOWS[j]
        pad=decode(logit[1],box[1],s) if box[1,4]>=.25 else np.zeros_like(gt,dtype='f')
        ball=decode(logit[0],box[0],s) if box[0,4]>=.25 else np.zeros_like(gt,dtype='f')
        keep=gt==1
        bmask=ball>.50
        if r['empty']:
            crops.append(np.dstack((patch(im,j),np.uint8(np.rint(patch(pad,j)*255)),patch(gt==2,j).astype('uint8')*255)))
            feat.append(np.stack([feature(pad>.50,[x,y]),feature(pad,[x,y])]))
        X,Y,W,H=cv.boundingRect(keep.astype('uint8'))
        touching=bool((X==0 or X+W==s or Y==0 or Y+H==s) and W*H>0)
        truth=keep.sum()>=10
        u,v,w,h,conf=box[0]
        # Match by box overlap; report mask overlap separately.
        inter=max(0,min(X+W,u+w/2)-max(X,u-w/2))*max(0,min(Y+H,v+h/2)-max(Y,v-h/2))
        bi=float(inter/(W*H+w*h-inter+1.e-8))
        tp=truth and conf>=.25 and bi>=.50
        cropedge=min(u-w/2,v-h/2,s-u-w/2,s-v-h/2)<1.5
        stats.append([truth,touching,conf,bi,tp,iou(bmask,keep),u+x-.5,v+y-.5,cropedge,
                        box[1,4],iou(pad>.50,gt==2),int((gt==2).sum()),int(keep.sum())])
        if viz:
            source=im[:,:,::-1].copy()
            for mask,col in [(pad>.5,(68,225,86)),(bmask,(10,207,255))]:
                source[mask]=np.uint8(.73*source[mask]+.27*np.array(col))
                cv.drawContours(source,cv.findContours(mask.astype('uint8'),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,col,1,cv.LINE_AA)
            pic.append(cv.resize(source,(320,320)))
    if viz:cv.imwrite(str(folder/(r['key']+'.jpg')),np.hstack(pic),[cv.IMWRITE_JPEG_QUALITY,95])
    return np.array(stats),np.array(feat),np.array(crops)
def main(args):
    t=time.monotonic();torch.set_num_threads(4 if args.cpu else 2)
    folder=Path(args.out);folder.mkdir(exist_ok=True)
    model=Reader(args.weights,'cpu' if args.cpu else 'cuda')
    rows=records(args.pilot)
    caps=[r for r in rows if r['empty']]
    crops=np.lib.format.open_memmap(folder/'patch.npy',mode='w+',shape=(len(caps),3,80,128,5),dtype='u1')
    store=[];features=[];index=0
    batch=args.batch
    with ThreadPoolExecutor(5) as pool:
        for at in range(0,len(rows),batch):
            seq=rows[at:at+batch]
            data=list(pool.map(get,seq))
            b,m=model.batch([im for pair in data for im in pair[0]])
            inputs=[(r,*pair,b[3*j:3*j+3],m[3*j:3*j+3],folder) for j,(r,pair) in enumerate(zip(seq,data))]
            for st,feats,patches in pool.map(process,inputs):
                store.append(st)
                if len(feats):
                    crops[index]=patches
                    index+=1;features.append(feats)
            if at%(batch*20)==0:print('inference',at,len(rows),round(time.monotonic()-t,1),flush=True)
    assert index==len(caps)
    crops.flush()
    np.savez_compressed(folder/'features.npz',X=np.stack(features),Y=np.stack([target(r['grip']) for r in caps]),ids=[r['id'] for r in caps],side=[r['side'] for r in caps],part=[r['split'] for r in caps])
    np.savez_compressed(folder/'results.npz',stats=np.array(store),ids=[r['id'] for r in rows],part=[r['split'] for r in rows],frame=[r['frame'] for r in rows],at=[r['at'] for r in rows],
        side=[r['side'] for r in rows],cams=[r['cams'] for r in rows],ball=[r['ball'] for r in rows],exposure=[r['exp'] for r in rows],empty=[r['empty'] for r in rows])
    print('done',len(rows),time.monotonic()-t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='eval')
    p.add_argument('--weights',default='vision.pt')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--batch',type=int,default=16)
    main(p.parse_args())
