import time,csv,json
from pathlib import Path
import cv2 as cv,numpy as np,torch
from ultralytics import YOLO
def run():
    cv.setNumThreads(1);torch.set_num_threads(2)
    frames=[]
    for f in sorted(Path().glob('meta?.jsonl')):
        frames.extend(r for r in map(json.loads,f.read_text().splitlines()) if r['split'] in ('val','test'))
    frames.sort(key=lambda r:r['key'].rsplit('_',1)[0]+'_'+str(r['j']))
    images=[cv.imread(f"data/images/{r['split']}/{r['key']}.jpg") for r in frames]
    assert len(frames)%3==0 and all(f['j']==i%3 for i,f in enumerate(frames))
    timing={}
    with open('detections.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['model','size','key','x1','y1','x2','y2','score'])
        for tag,ckpt,lab,n in [('pre640','yolo11n.pt',32,640),('pre320','yolo11n.pt',32,320),('fine320','best.pt',0,320)]:
            y=YOLO(ckpt)
            def step(imgs):
                return y.predict(imgs,classes=[lab],conf=.01,rect=False,verbose=False,imgsz=n,device=0,half=True)
            for k in range(7):step(images[k*3:k*3+3])
            ms=[]
            for k in range(0,len(frames),3):
                torch.cuda.synchronize();t=time.perf_counter()
                out=step(images[k:k+3])
                arr=[a.boxes.data.cpu().numpy() for a in out]
                torch.cuda.synchronize();ms.append(1000*(time.perf_counter()-t))
                for r,det in zip(frames[k:k+3],arr):
                    box=det[0,:5] if len(det) else [0]*5
                    w.writerow([tag,n,r['key'],*box])
            f.flush()
            timing[tag]=ms
            print(tag,len(ms),np.percentile(ms,[50,95,99,100]),flush=True)
    Path('gpu_ms.json').write_text(json.dumps(timing))
if __name__=='__main__':run()
