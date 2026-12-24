"""Full frames, independent of the latest-frame detector ring."""
import json,queue,subprocess,threading
from pathlib import Path

class Recorder:
    def __init__(self, path, name, spec):
        self.path,self.name=path,name
        self.spec=spec
        self.serial=spec[0]
        self.q=queue.Queue(maxsize=32)
        self.received=self.written=self.dropped=0
        self.error=None
        self.proc=None
        self.worker=threading.Thread(target=self.write,daemon=True)
        self.worker.start()

    def push(self,stamp,image):
        self.received+=1
        if self.error:
            self.dropped+=1
            return
        try:self.q.put_nowait((self.received,stamp,image))
        except queue.Full:self.dropped+=1

    def write(self):
        try:
            self.encode()
        except Exception as e:
            self.error=str(e)
            print('VIDEO ERROR',self.name,repr(e),flush=True)

    def encode(self):
        _,w,h,_,_=self.spec
        cmd=['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
             '-video_size',f'{w}x{h}','-framerate','60','-i','pipe:0','-an',
             '-filter_threads','1','-c:v','h264_nvenc','-preset','p3','-tune','ll',
             '-rc','constqp','-qp','17','-bf','0','-g','30','-pix_fmt','yuv420p',
             '-movflags','+frag_keyframe+empty_moov+default_base_moof',
             str(self.path/(self.name+'.mp4'))]
        with (self.path/(self.name+'.csv')).open('x',buffering=1) as times:
            times.write('video_index,capture_index,monotonic_s\n')
            with subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
                self.proc=p
                while True:
                    item=self.q.get()
                    if item is None:break
                    n,t,rgb=item
                    p.stdin.write(rgb.tobytes())
                    times.write(f'{self.written},{n-1},{t:.9f}\n')
                    self.written+=1
                p.stdin.close()
                if p.wait()!=0:raise RuntimeError('NVENC exit '+str(p.returncode))

    def finish(self):
        if self.worker.is_alive():
            try:self.q.put(None,timeout=.6)
            except queue.Full:
                self.error='encoder stalled'
                if self.proc:self.proc.terminate()

def close_video(path,writers):
    for w in writers:w.finish()
    data={}
    for w in writers:
        w.worker.join(1.2)
        if w.worker.is_alive():
            w.error='encoder timeout'
            if w.proc:w.proc.terminate()
        data[w.name]=dict(serial=w.serial,received=w.received,written=w.written,
                          dropped=w.dropped,error=w.error)
    (path/'video.json').write_text(json.dumps(data,indent=2))
    print('VIDEO',data,flush=True)

