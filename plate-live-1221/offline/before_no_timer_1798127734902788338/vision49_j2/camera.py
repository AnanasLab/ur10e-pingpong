"""Camera processes only. RGB and detector timestamps use host CLOCK_MONOTONIC."""
import subprocess, sys, time, json
from pathlib import Path
import cv2 as cv
import numpy as np
from contextlib import contextmanager, ExitStack
from time import monotonic as now

SIZES=(240,320,320)
def views(path):
    im=np.memmap(path/'frames','uint8','r',shape=(3,8,320,320,3))
    tm=np.memmap(path/'stamps','float64','r',shape=(3,8))
    return im,tm

def sample(maps):
    im,tm=maps
    ix=tm.argmax(axis=1)
    times=tm[np.arange(3),ix]
    rgb=[im[j,i,:k,:k].copy() for j,(i,k) in enumerate(zip(ix,SIZES))]
    if (times==tm[np.arange(3),ix]).all() and min(times)>0:
        return times,rgb

class Mixed:
    def __init__(self):
        from vision import Reader
        self.base=Reader('/det/vision.pt','cuda')
        self.left=Reader(Path(__file__).with_name('left.pt'),'cuda')
    def boxes(self,imgs):
        wrist,right=self.base.batch([imgs[0],imgs[2]])[0][:,0,:]
        left=self.left.batch([imgs[1]])[0][0,0,:]
        return np.stack((wrist,left,right))

def detection(path):
    cv.setNumThreads(1)
    net=Mixed()
    packets=np.memmap(path/'boxes','float64','w+',shape=(32,19))
    packets[:]=0
    blank=[np.zeros((n,n,3),'uint8') for n in SIZES]
    for _ in range(12):net.boxes(blank)
    (path/'ready').touch()
    while not (path/'live').exists():
        if (path/'finished').exists():return
        time.sleep(.02)
    src=views(path)
    gate=np.memmap(path/"record_from",dtype="float64",mode="r",shape=(1,))
    last=np.zeros(3);count=0
    with open(path/'detections.bin','wb') as log:
        while not (path/'finished').exists():
            if np.any(src[1].max(axis=1)<=last):
                time.sleep(.001)
                continue
            got=sample(src)
            if got is None:continue
            last,imgs=got
            det=net.boxes(imgs)
            p=packets[count%32]
            p[0]=0
            p[1:4]=last
            p[4:]=det.ravel()
            p[0]=now()
            if last.min()>=gate[0]:log.write(p.tobytes())
            count+=1
    print('detections',count)

class Feed:
    from plate import SHIFT as shift
    def __init__(self,path,alignment_only=False):
        self.alignment_only=alignment_only
        self.path=path
        self.maps=views(path)
        if alignment_only:return
        self.gate=np.memmap(path/"record_from",dtype="float64",mode="r+",shape=(1,))
        self.ring=np.memmap(path/'boxes','float64','r',shape=(32,19))
        self.since=0.
    def reset(self):
        self.epoch=self.since=now()
        self.gate[0]=self.epoch
    def read(self,t):
        table=self.ring.copy()
        ok=(table[:,0]>self.since)&(table[:,0]==self.ring[:,0])&(table[:,0]<=t)
        for p in sorted(table[ok],key=lambda p:p[0]):
            self.since=p[0]
            yield p[0],p[1:4],p[4:].reshape(3,5)

@contextmanager
def cameras(path,alignment_only=False):
    gate=np.memmap(path/"record_from",dtype="float64",mode="w+",shape=(1,))
    gate[0]=np.inf
    with ExitStack() as stack:
        jobs=[]
        def start(cmd,name):
            log=stack.enter_context((path/(name+'.log')).open('wb'))
            jobs.append(subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=(name=="capture")))
        def waitfor(test,desc,timeout):
            end=now()+timeout
            while not test():
                if any(p.poll() is not None for p in jobs) or now()>end:
                    raise RuntimeError('Не запустилось '+desc+'. Журналы '+str(path))
                time.sleep(.04)
        try:
            if not alignment_only:
                start(['bash','rgb_sim','vision49_j2/camera.py',str(path)],'detector')
            start([sys.executable,'-Bu','capture.py','3600',str(path)],'capture')
            print('Запуск камер' if alignment_only else 'Параллельный запуск камер и YOLO',flush=True)
            if not alignment_only:
                waitfor((path/'ready').exists,'YOLO',60)
            waitfor((path/'live').exists,'видео',30)
            source=Feed(path,alignment_only)
            if not alignment_only:waitfor(lambda: now()-source.ring[:,0].max()<.1,'распознавание',8)
            yield source
        finally:
            (path/'finished').touch()
            for p in jobs:
                try:p.wait(7)
                except subprocess.TimeoutExpired:p.terminate();p.wait(4)
            video=path/'video.json'
            if video.exists():
                stats=json.loads(video.read_text())
                print('Видео',path.resolve(),', '.join(f"{k} {v['written']} кадров" for k,v in stats.items()))
                if len(stats)!=3 or any(v['error'] or v['dropped'] or not v['written'] for v in stats.values()):
                    print('Неполная запись. Подробности в video.json и capture.log')
            elif np.isfinite(gate[0]):print('Нет подтверждения записи видео. Проверь capture.log')
            if 'source' in locals() and hasattr(source,'epoch'):
                (path/'epoch.txt').write_text(str(source.epoch))
            for name in ['frames','stamps','boxes','record_from']:
                (path/name).unlink(missing_ok=True)

if __name__=='__main__':
    if len(sys.argv)>1:
        detection(Path(sys.argv[1]))
    else:
        from backends.stand.jog.stand import exclusive
        path=Path('logs')/('camera-'+str(time.time_ns()))
        path.mkdir()
        with exclusive(),cameras(path) as source:
            print(path)
            source.reset()
            time.sleep(4)
        d=np.fromfile(path/'detections.bin').reshape(-1,19)[2:]
        print('packet rate',len(d)/(d[-1,0]-d[0,0]),'age_ms',np.percentile((d[:,0]-d[:,1:4].min(1))*1000,[50,95,100]))
        print('detections',np.sum(d[:,4:].reshape(-1,3,5)[:,:,4]>=.25,axis=0))

