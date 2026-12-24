"""Fine-tune a joint two-class YOLO11n segmentation head and pretrained visual features."""
import os,time,sys,json,cv2 as cv, torch, hashlib
from pathlib import Path
from ultralytics import YOLO
import ultralytics
def main():
    name=sys.argv[1]
    bs=int(sys.argv[2])
    print(torch.__version__,ultralytics.__version__,torch.cuda.get_device_name(),flush=True)
    assert hashlib.sha256(Path('ball_init.pt').read_bytes()).hexdigest()=='0ff99fda54bc29db0deef5eb18e9d2dcc51decafd8f414789595fef74c7b0494'
    for j in range(6):assert 'complete' in Path(f'logs/synth-{j}.log').read_text().splitlines()[-1]
    Path('racket.yaml').write_text('path: /work/data\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ball\n  1: rubber\n')
    cv.setNumThreads(1);torch.set_num_threads(2)
    deadline=float(os.environ['VISION_DEADLINE'])
    model=YOLO('yolo11n-seg.yaml').load('ball_init.pt')
    # Drop only redundant console progress. Keep all checkpoints and compact metrics.
    start=time.time()
    times=[]
    def bound(trainer):
        s=time.time()
        dt=s-(times[-1] if times else start)
        times.append(s)
        left=deadline-s
        if left<max(28,dt*1.2+20) or Path("finish_epoch").exists():trainer.stop=True
        print('EPOCH_END',trainer.epoch+1,round(dt,1),round(left),trainer.stop,trainer.metrics,flush=True)
    model.add_callback('on_fit_epoch_end',bound)
    model.train(data='/work/racket.yaml',device=0,project='/work/runs',name=name,epochs=28,patience=7,
        imgsz=384,batch=bs,workers=6,seed=985912,optimizer='AdamW',lr0=.0014,lrf=.06,weight_decay=.0005,
        warmup_epochs=1.2,amp=True,freeze=4,mosaic=.11,close_mosaic=8,mixup=0.,fliplr=.33,flipud=0.,
        translate=.065,degrees=4.,scale=.18,hsv_h=.011,hsv_s=.16,hsv_v=.14,cos_lr=True,cache=False,
        mask_ratio=2,overlap_mask=True,plots=False,verbose=False,save=True,exist_ok=False)
    print('FIT_OK',str(model.trainer.best),time.time()-start,flush=True)
if __name__=='__main__':main()
