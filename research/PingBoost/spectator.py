"""Replay an episode with an extra virtual spectator view. It never goes into policy()."""
from bench import *
from sensor import render_on,wrist,cv
from sorbonne.model import cameras
def look_at(pos,target):
    z=target-pos;z/=np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x)
    T=np.eye(4);T[:3,:3]=np.stack([x,np.cross(z,x),z],axis=1);T[:3,3]=pos
    return T
class Film:
    def __init__(self,key):
        self.key=key;self.frames=[]
        try:
            import av
            self.av=av
            self.container=av.open(key+'.mp4','w')
            self.stream=self.container.add_stream('libx264',rate=60)
            self.stream.width=1280;self.stream.height=800
            self.stream.pix_fmt='yuv420p';self.stream.options={'crf':'14','preset':'veryfast'}
        except Exception:
            self.av=None
            self.out=cv.VideoWriter(key+'.mp4',cv.VideoWriter_fourcc(*'mp4v'),60.,(1280,800))
            assert self.out.isOpened()
    def __call__(self,stamp,q,rgb):
        frame=rgb['left'].copy()
        self.frames.append(stamp)
        # Auxiliary camera and wrist are recorded separately.
        if self.av is None:self.out.write(frame[:,:,::-1])
        else:
            for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(frame,format='rgb24')):
                self.container.mux(packet)
    def end(self):
        if self.av is None:self.out.release()
        else:
            for packet in self.stream.encode():self.container.mux(packet)
            self.container.close()
        np.savetxt(self.key+'-time.txt',self.frames,fmt='%d')
def movie(i=0):
    rows=np.loadtxt('trials.csv',delimiter=',',skiprows=1)
    select('high');name='camera'+str(i)
    with Task(False,width=.0285) as task:
        wrap(task);renderer=render_on(task,('wrist','left'));e=task.e
        spectator=look_at(P+[.63,-.19,.246],P+[0,.116,.133])
        def shot(links,states):
            rig=cameras(links);rig['left']=spectator
            return renderer.capture(links,rig,states)[1]
        e.scene.capture=shot
        movie=Film(name);e.on_frame=movie
        r=trial(task,rows[i],Loft(),20,'rgb');movie.end()
        np.savez_compressed(name+'.npz',**r)
        print(name,r['stop'],r['h'].round(3),len(movie.frames),flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:movie(int(arg))
