"""Train on the training split only. Hold selection independent of test frames."""
import time,random,json,hashlib
from pathlib import Path
import torch,cv2
from ultralytics import YOLO
from collections import Counter
import numpy as np
assert hashlib.sha256(Path('yolo11n.pt').read_bytes()).hexdigest()=='0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1'
parts={k:set() for k in ('train','val','test')};counts=Counter()
for p in sorted(Path().glob('meta?.jsonl')):
    for line in p.read_text().splitlines():
        r=json.loads(line);s=r['split'];parts[s].add(r['i']);counts[s,r['status']]+=1
        lab=Path('data/labels',s,r['key']+'.txt').read_text()
        if lab:assert len(lab.split())==5 and all(0<=float(a)<=1 for a in lab.split()[1:])
        assert (Path('data/images',s,r['key']+'.jpg')).is_file()
assert parts==dict(train=set(range(1,36)),val=set(range(36,40)),test=set(range(40,48)))
print(counts,flush=True)
Path('split_counts.json').write_text(json.dumps({s:{k:counts[s,k] for k in ['full','partial','out']} for s in parts},indent=2))
Path('ball.yaml').write_text('path: '+str(Path("data").absolute())+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ping_pong_ball\n')
torch.set_num_threads(2);cv2.setNumThreads(1)
model=YOLO('yolo11n.pt')
t=time.monotonic()
model.train(data=str(Path('ball.yaml').absolute()),device=0,project=str(Path('run').absolute()),name='fit',epochs=14,patience=6,
 imgsz=320,batch=32,workers=3,seed=521381,optimizer='AdamW',lr0=.0012,lrf=.08,weight_decay=.0005,
 warmup_epochs=1.0,amp=True,freeze=8,mosaic=.20,close_mosaic=4,mixup=0.,fliplr=.5,flipud=0.,
 translate=.08,degrees=6.,scale=.24,hsv_h=.015,hsv_s=.30,hsv_v=.23,cos_lr=True,cache=False,
 plots=False,verbose=False,save=True,exist_ok=False)
print('seconds',time.monotonic()-t,flush=True)
