import ctypes as ct
import numpy as np
from pathlib import Path
import json,time,sys
lib=ct.CDLL(str(Path(__file__).with_name('sim.dylib').resolve()))
lib.run.argtypes=[ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p]*2+[ct.c_int]
lib.run.restype=None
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
