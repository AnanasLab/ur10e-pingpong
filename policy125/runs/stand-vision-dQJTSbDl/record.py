"""Finite, camera-only capture for inspecting three RGB streams."""
import pyrealsense2 as rs
import cv2 as cv
import numpy as np
import sys,time,json
from pathlib import Path
cv.setNumThreads(1)
out=Path(__file__).resolve().parent/sys.argv[1]
out.mkdir()
sec=float(sys.argv[2])
assert 0.3<=sec<=60
cams=[('218622271876',424,240),('333422301701',640,480),('341522301364',640,480)]
c=rs.context()
pipes=[]; hooks=[]; frames=[[],[],[]]; count=[0]*3
start=end=0.
def cb(j,w,h):
    def got(x):
        t=time.monotonic()
        if not x.is_frameset():return
        f=x.as_frameset().get_color_frame()
        if not f:return
        count[j]+=1
        if start<=t<end and len(frames[j])<int(sec*65):
            rgb=cv.cvtColor(np.frombuffer(f.get_data(),np.uint8,count=w*h*2).reshape(h,w,2),cv.COLOR_YUV2RGB_YUY2)
            if j:rgb=rgb[::-1,::-1].copy()
            frames[j].append((t,f.get_frame_number(),f.get_timestamp(),rgb))
    return got
try:
    for j in (1,0,2):
        s,w,h=cams[j]
        for retry in range(2):
            count[j]=0
            p=rs.pipeline(c);cfg=rs.config();cfg.enable_device(s)
            cfg.enable_stream(rs.stream.color,w,h,rs.format.yuyv,60)
            hooks.append(cb(j,w,h)); pf=p.start(cfg,hooks[-1]); pipes.append(p)
            a=pf.get_stream(rs.stream.color).as_video_stream_profile()
            assert (a.width(),a.height(),a.fps())==(w,h,60)
            until=time.monotonic()+4
            while count[j]<10 and time.monotonic()<until:time.sleep(.03)
            if count[j]>=10:
                break
            pipes.pop().stop()
            print("empty stream",s,flush=True)
            time.sleep(.4)
        else:
            raise RuntimeError("no frames from "+s)
    time.sleep(1.5)
    start=time.monotonic(); end=start+sec
    time.sleep(.35)
    if min(map(len,frames))<8:raise RuntimeError("not all streams ready")
    print("RECORDING",time.time(),[len(a) for a in frames],"remaining",round(end-time.monotonic(),1),flush=True)
    while time.monotonic()<end:
        time.sleep(min(5.,max(.01,end-time.monotonic())))
        print("remaining",round(end-time.monotonic(),1),[len(a) for a in frames],flush=True)
    time.sleep(.1)
finally:
    for p in reversed(pipes):p.stop()
imgs=[]
for j,ff in enumerate(frames):
    if len(ff)<2:raise RuntimeError('missing frames '+str(j))
    data=np.array([k[:3] for k in ff])
    t,ix,stamp=data.T
    print(cams[j],len(ff),round((len(t)-1)/(t[-1]-t[0]),2),'fps, missing',int(np.maximum(np.diff(ix)-1,0).sum()))
    np.save(out/f'time{j}.npy',data)
    arr=np.lib.format.open_memmap(out/f'rgb{j}.npy',mode='w+',dtype=np.uint8,shape=(len(ff),*ff[0][3].shape))
    for i,item in enumerate(ff):arr[i]=item[3]
    arr.flush()
    del arr
    im=ff[len(ff)//2][-1]
    if j==0: im=cv.copyMakeBorder(im,120,120,0,0,cv.BORDER_CONSTANT)
    imgs.append(im)
cv.imwrite(str(out/'views.jpg'),np.hstack(imgs)[:,:,::-1],[cv.IMWRITE_JPEG_QUALITY,95])
