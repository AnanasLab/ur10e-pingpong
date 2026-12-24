from collision import *
from zone import selected
from multiprocessing import Pool
def one(q):return test(q,0)
def save():
    for name in ['grid','rays']:
        q=np.load(name+'.npz')['q']
        with Pool(5) as pool:a=np.asarray(pool.map(one,q.reshape(-1,6),chunksize=48))
        a=a.reshape(*q.shape[:-1],2)
        print(name,a.reshape(-1,2).min(0),flush=True)
        np.save(name+'_blade.npy',a)
if __name__=='__main__':save()
