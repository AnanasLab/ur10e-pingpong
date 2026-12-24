from zone import *
from collision import test
from multiprocessing import Pool
def one(w):return test(w,0)
if __name__=='__main__':
    p,q,r,off=selected()
    # Rest to rest, through zero, both signs of each axis.
    path=[]
    for axis,span in enumerate([.40,.35,.28]):
        for d in (1,-1):
            t=np.arange(0,200)/200
            path.extend(np.eye(3)[axis]*span*d*(.5-.5*np.cos(2*np.pi*t))[:,None])
    path=np.vstack([path,[0,0,0]])
    w,J,k=ik(p+path,r,q,off)
    assert k.all()
    with Pool(5) as pool:b=np.array(pool.map(one,w,chunksize=20))
    dt=.024
    print('sweep',b.min(0),abs(np.diff(w,axis=0)).max()/dt,abs(np.diff(w,n=2,axis=0)).max()/dt**2)
    assert np.all(b>=[.010,.005])
    np.savez('travel.npz',q=w,path=path,dt=dt)
