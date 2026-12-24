import numpy as np, socket, os,time
import torch as t
class Tracker:
    def __init__(self):
        with t.random.fork_rng():
            from vision import Reader,WINDOWS
            self.reader=Reader('/det/vision.pt','cuda')
        self.wins=WINDOWS
        self.s=socket.socket(socket.AF_UNIX)
        self.s.settimeout(35)
        self.s.connect("rgb-"+os.environ["LIVE"]+".sock")
        self.f=self.s.makefile('rb')
        self.log=open(os.environ["LIVE"]+'-detections.csv','w')
        self.log.write('trial,solver_time,camera,u,v,score,valid\n')
        self.t0=time.monotonic()
    def read(self,w,frame):
        arr=t.zeros((w.n,3,2));valid=t.zeros((w.n,3),dtype=t.bool)
        ids=np.flatnonzero(frame[:,0].numpy()&w.active)
        if not len(ids):return arr,valid
        crops=[]
        for i in ids:
            self.s.sendall(w.plants[i].d.qpos.tobytes())
            for x,y,size in self.wins:
                buf=self.f.read(size*size*3)
                crops.append(np.frombuffer(buf,np.uint8).reshape(size,size,3))
        b,_=self.reader.batch(crops)
        b=b[:,0].reshape(len(ids),3,5)
        uv=b[:,:,:2];half=b[:,:,2:4]*.5
        win=np.asarray(self.wins)
        ok=(b[:,:,4]>=.25)&((uv-half).min(-1)>1.5)&((uv+half-win[None,:,2:3]).max(-1)<-1.5)
        full=uv+win[:,:2]-.5
        arr[ids]=t.as_tensor(full,dtype=t.float32)
        valid[ids]=t.as_tensor(ok)
        for j,i in enumerate(ids):
            for k in range(3):self.log.write('%d,%.5f,%d,%.3f,%.3f,%.4f,%d\n'%(i,w.plants[i].d.time,k,*full[j,k],b[j,k,4],ok[j,k]))
        return arr,valid
    def close(self):
        self.log.close();self.f.close();self.s.close()
