from zone import *
from multiprocessing import Pool
from collision import test
def one(w):return test(w,0)
if __name__=='__main__':
    p,q,r,off=selected()
    n=384;i=np.arange(n)
    z=1-2*(i+.5)/n;phase=i*np.pi*(3-5**.5)
    a=np.c_[np.sqrt(1-z*z)*np.cos(phase),np.sqrt(1-z*z)*np.sin(phase),z]
    a=np.vstack([a,-np.eye(3),np.eye(3)])
    rad=np.arange(1,22)*.02
    v=(a[:,None,:]*rad[None,:,None]).reshape(-1,3)
    w,J,k=ik(p+v,r,q,off,steps=14)
    score0=score(w,J)
    k&=(score0[:,4]>=33)&(score0[:,5]>.045)&(np.max(abs(w-q),1)<1.9)
    with Pool(5) as pool:b=np.array(pool.map(one,w,chunksize=24))
    np.savez_compressed('dirs.npz',q=w.reshape(len(a),-1,6),k=k.reshape(len(a),-1),b=b.reshape(len(a),-1,2),a=a,q0=q,rad=rad)
