import ctypes as ct
import numpy as np
from pathlib import Path
import json,time,sys
lib=ct.CDLL(str(Path(__file__).with_name('sim.dylib').resolve()))
lib.run.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_int]
lib.run.restype=None
lib.optics.argtypes=[ct.c_void_p]*5+[ct.c_double]
lib.optics.restype=None
lib.inspect_frames.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
lib.inspect_frames.restype=None
lib.set_side.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_double]
lib.set_side.restype=None
def side(name='left',sigma=0.):
    cam=json.loads(Path(__file__).with_name('cameras.json').read_text())[name]
    T=np.array(cam['T'])
    o=np.ascontiguousarray(T[:3,3]-[0.,-1.12,.405]);axes=np.ascontiguousarray(T[:3,:3].T)
    lib.set_side(o.ctypes.data,axes.ctypes.data,sigma)
def optics(name='stock',bias=0):
    global arrays
    with np.load(Path(__file__).with_name(name+'.npz')) as d:
        arrays=[np.ascontiguousarray(a,dtype=float) for a in (d['O'],d['C'].T,d['rays'],d['pixel'],d['depth'])]
    lib.optics(*[x.ctypes.data for x in arrays],bias)
optics()
def inspect_frames(t):
    t=np.ascontiguousarray(t,dtype=float)
    assert t.ndim==2 and t.shape[1]==10
    out=np.zeros((len(t),6));lib.inspect_frames(len(t),t.ctypes.data,out.ctypes.data)
    return out
# e_lo,hi, delay +/- spread, fps, xy sigma, release radius,speed,height_err,phase_err,spin*r, e_sigma, drops, velocity_noise, dt
conf=np.array([.90,.95,.104,.010,60,.001,.018,.045,.009,.010,.030,.004,.03,.004,.004])
# period, peak accel, phase, proportional/derivative slope, actuator frequency, damping, fit window
init=np.array([.33,1.52,.46,.74,.28,23.,.86,.102])
flat=init.copy();flat[3:5]=0
def run(p=init,c=conf,seed=320000,n=512,goal=100,trace=False):
    p,c=[np.ascontiguousarray(a,np.float64) for a in [p,c]]
    if len(p)==8:p=np.r_[p,0.]
    assert p.shape==(9,) and c.shape==(15,) and (not trace or n==1)
    y=np.zeros((n,12));t=np.zeros((int(.52*(goal+4)/c[-1]),10)) if trace else None
    lib.run(p.ctypes.data,c.ctypes.data,seed,n,goal,y.ctypes.data,t.ctypes.data if trace else None,len(t) if trace else 0)
    return (y,t[:int(y[0,10])]) if trace else y
def stats(y):
    return [int((y[:,0]>=100).sum()),*np.percentile(y[:,0],[10,50,90]).tolist(),round(y[:,0].mean(),2),np.bincount(y[:,1].astype(int),minlength=4).tolist(),*(y[:,2:8].mean(0)).round(5).tolist()]
if __name__=='__main__':
    for p in (init,flat):
        y=run(p,seed=5000)
        print(stats(y))
        for a in np.arange(.90,.95,.01):print(round(a,2),stats(y[(y[:,8]>=a)&(y[:,8]<a+.01)])[:6])
