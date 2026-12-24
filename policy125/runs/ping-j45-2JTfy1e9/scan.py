from learn import *
import fast,arm
# Same inputs, common random numbers. Change *only* allocation between tilt and vertical motion.
orig=configure
def varied(mode,lam):
    setup=orig(mode,lam)
    def f(e):
        setup(e)
        def pack(x):return t.tensor(x,device='cuda').float().repeat_interleave(n0).reshape(-1,1)
        e.arm.twist_per_z*=pack([i[0]/.75 for i in opts])
        e.arm.normal_per_z=e.arm.twist_per_z.flip(1)*e.arm.sign
        e.arm.gain=pack([i[1] for i in opts])
        e.arm.pivot=pack([i[2] for i in opts])
        e.arm.rise=pack([i[3] for i in opts])
        for x in (e.params,e.grip,e.body):x.copy_(fast.repeat(x))
    return f
import learn;learn.configure=varied
if __name__=='__main__':
    opts=[(b,g,z,r) for b in [.75,1.,1.25,1.5,1.75] for g in [1.3,1.5] for z in [.015,.020,.025] for r in [4.8,4.,3.5,3.2]]
    n0=128; fast.repeat=lambda x:x[:n0].repeat(len(opts),*([1]*(x.ndim-1)))
    with t.cuda.stream(t.cuda.Stream()):
        i,y=measure(net('selected.npz'),len(opts)*n0,33673,'field')
        results=[]
        for choice,x in zip(opts,y.reshape(len(opts),n0,-1)):
            a=summary(x);vals=a['rms'] or [999.]*5
            print(*choice,a['ge10'],a['stable'],a['z10'],*np.round(vals,3))
