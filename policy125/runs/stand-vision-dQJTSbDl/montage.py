"""Aligned on host arrival time, nearest frame at an output rate of 60 Hz."""
import numpy as np,cv2 as cv,sys,subprocess
from pathlib import Path
d=Path(sys.argv[1])
ts=[np.load(d/f'time{j}.npy')[:,0] for j in range(3)]
start=ts[0][0]
movies=[np.load(d/f'rgb{j}.npy',mmap_mode='r') for j in range(3)]
box=[np.load(d/f'box{j}.npy') for j in range(3)]
keys=['D405   WRIST','D455   LEFT','D455   RIGHT']
cv.setNumThreads(1)
def grab(t):
    frames=[]
    for j,(x,s) in enumerate([(92,240),(64,320),(266,320)]):
        k=np.argmin(abs(ts[j]-start-t))
        im=cv.resize(movies[j][k,:s,x:x+s],(384,384))
        a=np.full((432,392,3),(21,26,35),np.uint8)
        b=box[j][k,0];u,v,w,h=b[:4]*384/s
        color=(253,208,57) if b[4]>=.25 else (175,183,192)
        if b[4]>=.25:
            cv.circle(im,(round(u),round(v)),round(max(w,h)/2+5),color,2,cv.LINE_AA)
        a[44:428,4:388]=im
        cv.putText(a,keys[j],(13,28),cv.FONT_HERSHEY_SIMPLEX,.57,(232,237,244),1,cv.LINE_AA)
        cv.putText(a,('BALL %.2f'%b[4]) if b[4]>=.25 else 'BALL  -',(246,28),cv.FONT_HERSHEY_SIMPLEX,.54,color,1,cv.LINE_AA)
        frames.append(a)
    img=np.full((472,1176,3),(21,26,35),np.uint8)
    img[:432]=np.hstack(frames)
    cv.putText(img,'SORBONNE    /    PINGVISION                                    + %06.3f s'%t,(15,457),cv.FONT_HERSHEY_SIMPLEX,.58,(194,207,220),1,cv.LINE_AA)
    cv.putText(img,'HOST TIME    /    YOLO11n-seg',(871,457),cv.FONT_HERSHEY_SIMPLEX,.52,(161,180,202),1,cv.LINE_AA)
    return img
if __name__=='__main__':
    name=sys.argv[2]
    fps=float(sys.argv[3]); spans=list(map(float,sys.argv[4:]))
    with subprocess.Popen(['ffmpeg','-loglevel','error','-nostdin','-f','rawvideo','-pix_fmt','rgb24','-s','1176x472','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart','-n',str(d/(name+'.mp4'))],stdin=subprocess.PIPE) as proc:
        for a,b in zip(spans[::2],spans[1::2]):
            for f in range(round(a*60),round(b*60)):
                proc.stdin.write(grab(f/60).tobytes())
        proc.stdin.close()
        assert proc.wait()==0
    print(name,(d/(name+'.mp4')).stat().st_size)
