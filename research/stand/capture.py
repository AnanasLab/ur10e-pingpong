import numpy as np,subprocess,sys,time,csv
from cameras import video_path
from detect import Tracker,cams,cv
from pathlib import Path
import pyrealsense2 as rs
stem=Path('inspect')/sys.argv[1]
n=int(sys.argv[2])
assert 60<=n<=1800
assert subprocess.run(['fuser',video_path(2)]).returncode==1
cam=rs.pipeline()
cfg=rs.config()
cfg.enable_device("218622271876")
cfg.enable_stream(rs.stream.color,424,240,rs.format.yuyv,60)
tracker=Tracker(cams[0])
raw=[]
stat=[]
profile=cam.start(cfg)
try:
    for k in range(n+30):
        f=cam.wait_for_frames(timeout_ms=1800).get_color_frame()
        t=time.monotonic_ns()/1e6
        if k<30:continue
        im=cv.cvtColor(np.frombuffer(f.get_data(),dtype=np.uint8,count=240*424*2).reshape((240,424,2)),cv.COLOR_YUV2BGR_YUY2)
        xy,count=tracker.locate(im)
        ms=time.monotonic_ns()/1e6-t
        stat.append([k-30,t,f.get_frame_number(),f.get_timestamp(),*xy,count,ms])
        raw.append(im)
finally:cam.stop()
s=np.array(stat)
np.savetxt(str(stem)+'.csv',s,fmt='%.6f',delimiter=',',header='frame,host_ms,counter,sdk_ms,x_mm,y_mm,inliers,proc_ms',comments='')
print('n,fps,dropped',len(s),(len(s)-1)*1000/(s[-1,1]-s[0,1]),s[-1,2]-s[0,2]+1-len(s),'finite',np.isfinite(s[:,4]).sum(),'support percentiles',np.percentile(s[:,6],[0,50,95,100]),'proc',np.percentile(s[:,7],[50,95,100]),flush=True)
for name,k in [('mid',n//2),('best',int(np.argmax(s[:,6]))),('last',n-1)]:
    cv.imwrite(str(stem)+'-'+name+'.png',raw[k])
if sys.argv[1]!='empty':
    np.save(str(stem)+'-frames.npy',np.array(raw))

