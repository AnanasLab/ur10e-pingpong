"""Batched plate dynamics and timestamped sensor model, CUDA only."""
from pathlib import Path
import numpy as np, torch as t, json,time,ctypes as ct
from architecture import JointTiny

def configure():
    raw=np.load('contact.npy')
    _,x,y,v,e,w,s,mu,T=raw.T
    valid=(abs(x)<.059)&(abs(y)<.071)&(abs(w-e)<.055)
    # Solver sampling compensated with two half-intervals of gravity. Fit only interior impacts.
    X=np.stack([x*0+1,(x/.075)**2,(y/.075)**2,y/.075,1/v-.45],1)
    fit=np.linalg.lstsq(X[valid],(w-e)[valid],rcond=None)[0]
    fit=np.r_[fit,np.median(s[valid])]
    cam=[]
    for i,c in enumerate(json.load(open('K60.json'))):
        R=np.array(c['T'])
        K=c['K']
        cam.extend(np.r_[R[:3,3]-[.1,-1.03,.15708],R[:3,:3].T.ravel(),K[0][0],K[1][1],K[0][2]-[92,64,266][i],K[1][2],c['D']])
    drives=np.array([r['params'] for r in json.load(open('drives.json'))])
    constants=np.r_[cam,drives.flatten(),np.load('actor_ms.npy').flatten(),fit].astype('f')
    assert constants.size==3*21+13*3+1000+6
    lib=ct.CDLL('./sim.so')
    lib.advance.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*10+[ct.c_int]*2
    lib.config.argtypes=[ct.c_void_p]
    assert lib.config(constants.ctypes.data)==0
    b=1/(1+np.tan(np.pi/125))
    a=-2*b*np.cos(2*np.pi*6.15/125)
    c=np.array([b,a,b,a,2*b-1,10/45,1,1,0],dtype='f')
    assert lib.set_cfg(ct.c_void_p(c.ctypes.data))==0
    assert lib.set_eta(ct.c_float(16.))==0
    return lib,fit

def settings():
    t.set_num_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.manual_seed(12677)
    t.cuda.set_per_process_memory_fraction(.45)
    return configure()
def network(path):
    model=JointTiny()
    with np.load(path) as a:
        model.load_state_dict({k:t.from_numpy(a[k]) for k in a.files})
    return model.cuda()

class World:
    def __init__(self,lib,n,fixed=False):
        self.n=n;self.lib=lib;self.fixed=fixed
        self.S=t.zeros((n,lib.bytes()),device='cuda',dtype=t.uint8)
        self.m=t.tensor(np.load('mounts.npy'),dtype=t.float32,device='cuda')
        assert self.m.shape==(288,159)
        self.cases=t.tensor(np.load('test_cases.npy' if n==100 else 'val.npy'),device='cuda',dtype=t.float32) if fixed else None
        if fixed:assert self.cases.shape==(n,76)
        def alloc(k):return t.zeros((n,k),device='cuda')
        self.stats=alloc(35);self.mem=alloc(1296);self.heights=alloc(100)
        self.x=alloc(314);self.transition=alloc(4);self.first=alloc(1)
        self.action=alloc(6)
    def advance(self,act,seed=0):
        assert act.is_contiguous() and act.shape==(self.n,6) and act.dtype==t.float32
        args=[self.S,self.m,self.cases,act,self.stats,self.heights,self.transition,self.mem,self.x,self.first]
        code=self.lib.advance(t.cuda.current_stream().cuda_stream,self.n,*[v.data_ptr() if v is not None else None for v in args],seed,int(self.fixed))
        if code:raise RuntimeError('kernel error %d'%code)
    def reset(self,seed):
        self.stats.zero_();self.heights.zero_();self.advance(self.action,seed)
def report(stats):
    a=stats[stats[:,0]>0]
    active=a[a[:,8]>0]
    if not len(a):return {}
    return dict(n=len(a),armed=len(active),mean=float(a[:,1].mean()),median=float(np.median(a[:,1])),ten=int((a[:,1]>=10).sum()),hundred=int((a[:,1]>=100).sum()),hundred_ge25=int(a[:,3].sum()),good=float(a[:,2].mean()),first=float(a[a[:,1]>0,4].mean()*100) if np.any(a[:,1]>0) else None,v=float(np.median(a[a[:,1]>0,5])) if np.any(a[:,1]>0) else None,moment=float(np.median(a[:,10])),force=float(np.median(a[:,11])),jerk=float(np.median(a[:,12])),delay=float(np.median(a[:,9])),blocked=int(a[:,13].sum()),ret=float(a[:,6].mean()),cost=a[:,16:24].mean(0).tolist())
@t.no_grad()
def validate(lib,net,tag):
    w=World(lib,100,True);w.reset(2450)
    def tick():
        act=net(w.x)[:,:6].contiguous()
        w.advance(act)
    for _ in range(10):tick()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        for _ in range(5):tick()
    for _ in range(1000):graph.replay()
    a=w.stats.cpu().numpy();h=w.heights.cpu().numpy()
    assert np.isfinite(a).all() and (a[:,0]==1).all()
    np.savez(tag+'.validation.npz',stats=a,heights=h)
    result=report(a)
    print(json.dumps(dict(validation=tag,**result)),flush=True)
    return result
if __name__=='__main__':
    lib,fit=settings()
    print('fit',fit,'bytes',lib.bytes())
    net=network('paired.npz')
    validate(lib,net,'paired')
    w=World(lib,8192);w.reset(5531)
    @t.no_grad()
    def tick():
        w.advance(net(w.x)[:,:6].contiguous())
    for _ in range(10):tick()
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        for _ in range(8):tick()
    t.cuda.synchronize();start=time.monotonic()
    for _ in range(64):graph.replay()
    t.cuda.synchronize()
    print('benchmark',w.n*512/(time.monotonic()-start),report(w.stats.cpu().numpy()),'max cuda',t.cuda.max_memory_allocated())

