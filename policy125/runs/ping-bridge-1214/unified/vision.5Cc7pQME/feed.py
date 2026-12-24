"""Only RealSense capture. Single writer per stream. Slots published after RGB copy."""
import time,sys
from pathlib import Path
import numpy as np, cv2 as cv, pyrealsense2 as rs
cv.setNumThreads(1)
cams=[('218622271876',424,240,92,240),('333422301701',640,480,64,320),('341522301364',640,480,266,320)]
N=8
images=np.memmap('frames',mode='w+',shape=(3,N,320,320,3),dtype=np.uint8)
stamps=np.memmap('stamps',mode='w+',shape=(3,N),dtype=np.float64)
stamps[:]=0.
count=[0]*3
pipes=[]; hooks=[]
def make(j):
    s,w,h,x,k=cams[j]
    def cb(frame):
        tm=time.monotonic()
        if not frame.is_frameset():return
        f=frame.as_frameset().get_color_frame()
        if not f:return
        a=np.frombuffer(f.get_data(),dtype=np.uint8,count=w*h*2).reshape(h,w,2)
        rgb=cv.cvtColor(a,cv.COLOR_YUV2RGB_YUY2)
        if j:rgb=rgb[::-1,::-1]
        i=count[j]%N
        stamps[j,i]=0
        images[j,i,:k,:k]=rgb[:k,x:x+k]
        stamps[j,i]=tm
        count[j]+=1
    return cb
try:
    for j in (1,0,2):
        s,w,h,x,k=cams[j]
        for attempt in range(3):
            p=rs.pipeline();cfg=rs.config();cfg.enable_device(s)
            cfg.enable_stream(rs.stream.color,w,h,rs.format.yuyv,60)
            hooks.append(make(j))
            try:p.start(cfg,hooks[-1])
            except RuntimeError:
                if attempt==2:raise
                time.sleep(.5);continue
            pipes.append(p)
            until=time.monotonic()+3
            while count[j]<9 and time.monotonic()<until:time.sleep(.02)
            if count[j]>=9:break
            pipes.pop().stop()
        else:raise RuntimeError('no camera '+s)
    time.sleep(1.)
    Path('live').touch()
    until=time.monotonic()+float(sys.argv[1])+8
    while not Path('finished').exists() and time.monotonic()<until:time.sleep(.15)
finally:
    for p in reversed(pipes):p.stop()
    print('CAMERAS STOPPED',count)
