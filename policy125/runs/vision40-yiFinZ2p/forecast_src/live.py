"""Closed-loop scoring with projected observations replaced by RGB -> YOLO -> tracker."""
import framebus
from check_control import *
from vision import Reader,WINDOWS
import os
class Bus:
    def __init__(self,ids,D):
        self.ids=ids
        self.N=len(ids)
        self.tick,self.reply,self.poses,self.images=framebus.create(self.N)
        self.model=Reader('vision.pt','cuda')
        self.start=time.time();self.n=0
        self.zeros=t.zeros(len(ids),3,2,device='cuda')
        self.D=D;self.batch_times=[]
        self.triplets=0
    def reset(self):
        self.prev=None
    def get(self,q,x,active,step):
        self.uv=self.zeros.clone()
        vis=t.zeros((len(q),3),device='cuda',dtype=t.bool)
        if (step+1)*24//25<=step*24//25:return self.uv,vis
        use=np.flatnonzero(active.cpu().numpy())
        if not len(use):return self.uv,vis
        self.n+=1
        self.triplets+=len(use)
        # Renderer only: no geometry or labels flow back except RGB.
        a=t.cat([q,x],1).cpu().numpy()
        self.poses[use,0]=self.ids[use]
        self.poses[use,1]=step
        self.poses[use,2:11]=a[use]
        self.poses[use,11:14]=self.D['state'][self.ids[use],0,9:12] if self.prev is None else ((a[use,6:]-self.prev[use,6:])/.016)
        self.poses[use,14:17]=self.D['state'][self.ids[use],0,12:15]
        self.poses[use,17:23]=0 if self.prev is None else (a[use,:6]-self.prev[use,:6])/.016
        self.prev=a
        self.tick[use]=self.n
        start=time.time()
        while not (self.reply[use]==self.n).all():
            if time.time()-start>48:raise TimeoutError(self.reply.copy())
            time.sleep(.0005)
        rgb=[self.images[u,v,:s,:s] for u in use for v,(_,_,s) in enumerate(WINDOWS)]
        a=time.perf_counter()
        b,_=self.model.batch(rgb)
        self.batch_times.append([len(use),1000*(time.perf_counter()-a)])
        b=b[:,0].reshape(len(use),3,5)
        uv=b[:,:,:2];half=b[:,:,2:4]*.5
        size=np.array([s for _,_,s in WINDOWS])[None,:,None]
        ok=(b[:,:,4]>=.25)&((uv-half).min(-1)>1.5)&((uv+half-size).max(-1)<-1.5)
        self.uv[use]=t.as_tensor(uv+np.array(WINDOWS)[:,:2]-.5,dtype=t.float32,device='cuda')
        vis[use]=t.as_tensor(ok,device='cuda')
        return self.uv,vis
    def finish(self):
        self.tick[:]=-1
@t.inference_mode()
def check(n):
    fast.Fast.use_planned_reset=Path('planned_reset_enabled').exists()
    D=dict(np.load('traj.npz'))
    data=dict(np.load('eval/all.npz'))
    mask=(data['part']=='test')&(data['ids']<2120+n)
    ids=data['ids'][mask];assert np.array_equal(ids,np.arange(2120,2120+n))
    guesses=data['selected'][mask]
    model=build('cuda')
    b=Bus(ids,D)
    result=dict(planned_reset=fast.Fast.use_planned_reset,ids=ids.tolist(),samples=int(os.getenv('SAMPLES','1')))
    try:
        tests=[('corrected',guesses)]
        if not Path('only_corrected').exists():tests.append(('raw',None))
        for mode,g in tests:
            b.reset()
            result[mode]=run(ids,g,model,'cuda',D,reader=b)
            result['triplets']=b.triplets
            Path('eval/live.json').write_text(json.dumps(result,indent=2))
            print('RESULT',mode,result[mode],b.triplets,time.time()-b.start,flush=True)
    finally:b.finish()
if __name__=='__main__':check(int(sys.argv[1]))
