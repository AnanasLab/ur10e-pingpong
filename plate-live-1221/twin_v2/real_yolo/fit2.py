import os,time,torch,cv2 as cv
from ultralytics import YOLO
from pathlib import Path
import csv
def main():
 deadline=float(os.environ['VISION_DEADLINE'])
 torch.set_num_threads(2);cv.setNumThreads(1)
 print(torch.cuda.get_device_properties(0))
 model=YOLO('stage1.pt')
 timing=[time.time()]
 def bound(t):
  now=time.time();dt=now-timing[-1];timing.append(now)
  remain=deadline-now
  if remain<max(dt*1.2+12,25):t.stop=True
  print('EPOCH',t.epoch+1,round(dt,2),round(remain),t.stop,t.metrics,flush=True)
 model.add_callback('on_fit_epoch_end',bound)
 model.train(data='/work/hard.yaml',device=0,project='/work/runs',name='contact',epochs=102,patience=0,
  imgsz=384,batch=64,workers=6,seed=19325,optimizer='AdamW',lr0=.00018,lrf=.07,weight_decay=.0005,
  warmup_epochs=2,amp=True,freeze=4,mosaic=.07,close_mosaic=0,mixup=0.,fliplr=.2,flipud=0.,
  translate=.068,degrees=3.,scale=.15,hsv_h=.01,hsv_s=.21,hsv_v=.22,cos_lr=True,cache='ram',
  mask_ratio=2,overlap_mask=True,plots=False,verbose=False,save=True,exist_ok=False)
 print('FIT_OK',model.trainer.best)
if __name__=='__main__':main()
