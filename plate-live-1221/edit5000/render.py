import sys, os, subprocess, time, math, functools, json
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageFont, ImageDraw
cv.setNumThreads(1)
root=Path(__file__).resolve().parent
src=root.parent/'logs/real-1798120806652081652'
ts=np.loadtxt(src/'right.csv',delimiter=',',skiprows=1)
assert np.array_equal(ts[:,0],np.arange(len(ts))) and np.all(np.diff(ts[:,2])>0)
ts=ts[:,2]-ts[0,2]
cap=cv.VideoCapture(str(src/'right.mp4'),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS, 6])
print('input',cap.isOpened(),len(ts),ts[-1])
S=3
font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
big=ImageFont.truetype(font,S*30)
small=ImageFont.truetype(font,S*18)
accent=(94,248,207,255)
white=(253,254,255,255)
@functools.lru_cache(maxsize=40)
def badge(label,isvel):
    face=small if isvel else big
    x0,y0,x1,y1=face.getbbox(label)
    width=math.ceil((x1-x0)/S)
    w,h=(width+47,34) if isvel else (width+29,47)
    im=Image.new('RGBA',(w*S,h*S))
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((0,0,w*S-1,h*S-1),radius=9*S,fill=(6,18,28,202),outline=(255,255,255,55),width=2)
    left=10 if isvel else 16
    d.text((left*S-x0,(h*S-(y1-y0))//2-y0),label,font=face,fill=white)
    if isvel:
        for i in (0,1):
            x=(w-26+8*i)*S
            d.polygon([(x,11*S),(x+3*S,11*S),(x+8*S,17*S),(x+3*S,23*S),(x,23*S),(x+5*S,17*S)],fill=accent)
    else:
        d.rounded_rectangle((7*S,12*S,10*S,35*S),radius=S*1.5,fill=accent)
    a=np.asarray(im.resize((w,h),Image.Resampling.LANCZOS))
    alpha=a[:,:,3:4].astype(np.float32)/255
    return a[:,:,2::-1]*alpha,1-alpha
def paint(frame,speed,hit):
    velocity=('1' if speed<=1 else '20' if speed>=19.995 else f'{speed:.2f}')+'×'
    for label,vel in ((velocity,True),(str(hit),False)):
        color,k=badge(label,vel)
        h,w=k.shape[:2]
        y=16 if vel else 480-16-h
        roi=frame[y:y+h,16:16+w]
        roi[:]=(roi*k+color+.5).astype(np.uint8)
    return frame
if sys.argv[1]=='preview':
    cap.set(cv.CAP_PROP_POS_FRAMES,685)
    ok,frame=cap.read()
    cv.imwrite(str(root/'demo.jpg'),paint(frame,12.45,5347),[cv.IMWRITE_JPEG_QUALITY,96])
    sys.exit()
start,end=map(float,sys.argv[1:3])
hits=np.loadtxt(root/'hits.txt').reshape(-1)
assert 0<=start<hits[0]<hits[-1]<=end<=ts[-1]+.02 and np.all(np.diff(hits)>0)
# Integrate the speed in output time, fixing the start, end and the 20 s plateau.
fps=60
ramp_n=round((end-start-20)*math.log(20)*fps/19)
u=np.arange(1200+ramp_n+1)/fps
v=np.exp(np.maximum(0,u-20)*math.log(20)/(ramp_n/fps))
clock=start+np.minimum(u,20)+(end-start-20)*(v-1)/19
idx=np.minimum(np.searchsorted(ts,clock),len(ts)-1)
idx-=np.logical_and(idx>0,clock-ts[idx-1]<ts[idx]-clock)
score=np.searchsorted(hits,ts[idx]+1/120,side='right')
if score[-1]<len(hits):score[-1]=len(hits)
assert np.all(np.diff(idx)>=0) and score[0]==0 and score[-1]==len(hits)
print('timeline',len(u),u[-1],clock[0],clock[-1],v[0],v[-1],score[-1],flush=True)
np.savetxt(root/'timeline.csv',np.stack([u,clock,idx,ts[idx],v,score],axis=1),fmt=['%.6f','%.6f','%d','%.6f','%.6f','%d'],header='output_s,ideal_s,index,camera_s,speed,hits',delimiter=',')
tmp=root/'build.mp4'
cmd=['ffmpeg','-loglevel','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24','-s:v','640x480','-framerate','60','-i','pipe:0','-an','-c:v','libx264','-threads','9','-preset','fast','-crf','16','-pix_fmt','yuv420p','-g','120','-movflags','+faststart',str(tmp)]
now=time.monotonic()
with subprocess.Popen(cmd,stdin=subprocess.PIPE) as out:
    j=-1
    for i,desired in enumerate(idx):
        while j<desired:
            if not cap.grab():raise RuntimeError(('grab',j+1))
            j+=1
        ok,frame=cap.retrieve()
        if not ok:raise RuntimeError(('retrieve',j))
        out.stdin.write(paint(frame,v[i],score[i]))
        if i%2400==0:print(i,j,'elapsed',round(time.monotonic()-now,1),flush=True)
    out.stdin.close()
    rc=out.wait()
if rc:raise RuntimeError(rc)
cap.release()
info=json.loads(subprocess.check_output(['ffprobe','-v','error','-of','json','-show_streams','-count_frames',str(tmp)]))['streams']
assert len(info)==1 and int(info[0]['nb_read_frames'])==len(u) and info[0]['r_frame_rate']=='60/1'
tmp.replace(root/'right-rally.mp4')
print('DONE',len(u),time.monotonic()-now,flush=True)

