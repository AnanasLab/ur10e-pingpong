"""Live detector and causal tracking. Isolated from the robot network."""
import cv2 as cv, numpy as np, torch as t,sys,time,json
from pathlib import Path
from vision import Reader,WINDOWS
from camera import Cameras
from entry_gate import bootstrap

cv.setNumThreads(1);t.set_num_threads(1)
clock=time.monotonic
@t.inference_mode()
def main(sec):
    net=Reader('vision.pt','cuda')
    from tracker import Track, RallyTrack
    from stream import publish
    rally='--rally' in sys.argv
    predictor=RallyTrack() if rally else Track()
    if rally:
        predictor.update([],0.)
    # Asynchronous cameras can produce batches of one, two or three frames.
    blanks = [np.zeros((s,s,3),np.uint8) for x,y,s in WINDOWS]
    for size in (1, 2, 3):
        for _ in range(8):
            net.batch(blanks[:size])

    Path('ready').touch()
    end=clock()+45
    while not Path('live').exists():
        if Path('stop').exists():return
        if clock()>end:raise TimeoutError('camera')
        time.sleep(.03)
    im=np.memmap('frames',mode='r',shape=(3,8,320,320,3),dtype=np.uint8)
    tm=np.memmap('stamps',mode='r',shape=(3,8),dtype=np.float64)
    start=clock()
    last=np.zeros(3)
    tick=0;report=0
    n=0;trigger=0;best=0
    with open('shadow.jsonl','x',buffering=1) as f:
        while clock()-start<sec and not Path('stop').exists():
            now=clock()-start
            if now<tick:
                time.sleep(min(.002,tick-now));continue
            tick=max(tick+.016,now+.003)
            batch=[];labels=[]
            for j,(x,y,s) in enumerate(WINDOWS):
                i=tm[j].argmax();stamp=tm[j,i]
                if stamp<=last[j] or clock()-stamp>.04:continue
                rgb=im[j,i,:s,:s].copy()
                if tm[j,i]!=stamp:continue
                batch.append(rgb);labels.append((j,stamp-start));last[j]=stamp
            if not labels:time.sleep(.001);tick=now+.001;continue
            boxes,_=net.batch(batch)
            items=[]
            for (j,ts),bb in zip(labels,boxes):
                x,y,s=WINDOWS[j];u,v,w,h,c=map(float,bb[0])
                good=c>=.25 and min(u-w/2,v-h/2,s-u-w/2,s-v-h/2)>1.5
                items.append([j,ts,u+x-.5,v+y-.5,c,float(bb[1,4]),good])
            if min(last)<clock()-.050:continue
            now=clock()
            armed=Path('armed.json')
            T=Path('pose.json')
            track=None
            if armed.exists() and T.exists():
                epoch=json.loads(armed.read_bytes())
                items=[v for v in items if v[1]+start>=epoch]
                track=predictor.update(items,now-start,json.loads(T.read_bytes()))
            flight=predictor.flight if rally else 0
            publish(Path('packet.json'),dict(time=now,track=track,flight=flight))
            f.write(json.dumps(dict(time=now,start=start,items=items,track=track,flight=flight))+'\n')
            n+=1
            if now-start>=report:
                print('VISION',round(now-start,2),n)
                report+=5
    print('VISION DONE',n)
try:main(float(sys.argv[1]))
finally:Path('finished').touch()
