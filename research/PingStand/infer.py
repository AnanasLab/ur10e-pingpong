"""Standalone detector review. No commands or robot interface."""
from pathlib import Path
import sys,json
from vision import Reader,WINDOWS,KEYS,decode
import numpy as np,cv2 as cv
cv.setNumThreads(1)
net=Reader('vision.pt','cpu')
for name in sys.argv[1:]:
    out=Path(name)
    frames=[]; records=[]; views=[]; raw=[]
    for j,(x,y,s) in enumerate(WINDOWS):
        rgb=np.load(out/f'rgb{j}.npy',mmap_mode='r')
        raw.append(rgb)
        times=np.load(out/f'time{j}.npy')
        bat=[a[y:y+s,x:x+s] for a in rgb]
        box,mask=map(np.concatenate,zip(*(net.batch(bat[k:k+12]) for k in range(0,len(bat),12))))
        np.save(out/f'box{j}.npy',box)
        ok=(box[:,:,4]>=[.25,.50])
        ball=box[:,0]
        edge=((ball[:,:2]-ball[:,2:4]/2).min(1)<=1.5)|((ball[:,:2]+ball[:,2:4]/2).max(1)>=s-1.5)
        accepted=ok[:,0]&~edge
        result=dict(camera=KEYS[j],n=len(bat),detections=ok.sum(0).tolist(),ball_valid=int(accepted.sum()),
                    median=np.median(box[:,:,4],0).round(4).tolist(),peak=box[:,:,4].max(0).round(4).tolist())
        records.append(result)
        print(name,result,flush=True)
        frames.append((bat,box,mask,ok,times[:,0]))
    (out/'stats.json').write_text(json.dumps(records,indent=2))
    lo=max(f[4][0] for f in frames)
    hi=min(f[4][-1] for f in frames)
    for t in np.linspace(lo,hi,7)[1:-1]:
        trip=[]
        for j,(bat,box,mask,ok,ts) in enumerate(frames):
            k=np.argmin(abs(ts-t));side=len(bat[k])
            vis=cv.resize(bat[k],(384,384))
            for c,color in enumerate(((255,205,0),(0,239,225))):
                if ok[k,c]:
                    prob=decode(mask[k,c],box[k,c],side)
                    m=(cv.resize(prob,(384,384))>.5).astype('uint8')
                    cv.drawContours(vis,cv.findContours(m,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0],-1,color,2,cv.LINE_AA)
                    if c==0:
                        u,v,w,h=box[k,c,:4]*384/side
                        cv.circle(vis,(round(u),round(v)),round(max(w,h)/2)+5,color,1,cv.LINE_AA)
            title=KEYS[j]+'    ball %.2f    rubber %.2f'%tuple(box[k,:,4])
            vis=cv.copyMakeBorder(vis,32,0,0,0,cv.BORDER_CONSTANT,value=(22,28,36))
            cv.putText(vis,title,(9,22),cv.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv.LINE_AA)
            trip.append(vis)
        views.append(np.hstack(trip))
    for f,img in [('triplet',views[2]),('series',np.vstack(views))]:
        cv.imwrite(str(out/(f+'.jpg')),img[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,95])
