import sys;sys.path.insert(0,"twin_v2/real_yolo")
from traincal import *
from adapt import Ballistic
import lag,time
from truth import read
import multiprocessing as mp
def freeze():
    cal=fitopt()
    tr,y=build('train',cal)
    A=np.stack(list(map(features,tr)))
    W=ridge(A,y-tr[:,:2],2)
    np.savez(folder/'params.npz',W=W,cal=cal,offset=np.median(y-tr[:,:2],axis=0))
def run(n):
    b,t,ep,st=read(n);b[:,0]+=.00223
    box=b[:,4:].reshape(-1,3,5).copy()
    box[:,1]=np.load(folder.parent/('boxes-'+n+'.npy'),mmap_mode='r')[:,1,0]
    test=n in lag.sessions
    ref=np.load(folder.parent/(('ref-' if test else 'pool-')+n+'.npy'))
    lag.Ballistic=Ballistic
    new,_=lag.forecast(box,b,st,ep)
    if test:
        old=np.load(folder.parent/('lag-plans-'+n+'-2.npy'))
    else:
        lag.Ballistic=Original
        old,_=lag.forecast(box,b,st,ep)
    assert np.allclose(old[:,:3],new[:,:3],equal_nan=True)
    offset=np.load(folder/'params.npz')['offset']
    result=[]
    for r in ref:
        at=r[0]
        i=np.searchsorted(old[:,0],at-.150,side='right')-1
        tm,stamp,cross=old[i,:3]
        if i<0 or not np.isfinite(stamp) or tm-stamp>.35 or cross-tm<=.07:
            result.append([at,*r[1:4],r[6],*([np.nan]*10)]);continue
        e=old[i,3:5]-r[1:3];fixed=new[i,3:5]-r[1:3]
        result.append([at,*r[1:4],r[6],(cross-at)*1000,*np.r_[e,np.linalg.norm(e),e+offset,np.linalg.norm(e+offset),fixed,np.linalg.norm(fixed)]*1000])
    return result
def compare(group):
    names=[r['session'] for r in rows if r['group']==group]
    with mp.Pool(5) as pool:res=pool.map(run,names)
    with open(folder/(group+'-adapt.csv'),'w') as f:
        wr=csv.writer(f)
        wr.writerow('session t_s ref_x_m ref_y_m ref_z_m height_m dt_ms old_dx_mm old_dy_mm old_error_mm offset_dx_mm offset_dy_mm offset_error_mm new_dx_mm new_dy_mm new_error_mm'.split())
        for n,data in zip(names,res):
            for row in data:wr.writerow([n,*row])
    sets=[np.array([x for x in data if np.isfinite(x[-1])]) for data in res]
    sets=[z for z in sets if len(z)]
    a=np.vstack(sets);print(group,len(names),len(sets),sum(map(len,res)),len(a))
    for k in [6,9,12]:
        print(k,'bias',np.median(a[:,k:k+2],axis=0).round(3),'abs',np.percentile(abs(a[:,k:k+2]),[50,95],axis=0).round(3),'q',np.percentile(a[:,k+2],[50,90,95,99,100]).round(3),'gt10,20',sum(a[:,k+2]>10),sum(a[:,k+2]>20))
    print('wins',sum(np.median(z[:,14])<np.median(z[:,8]) for z in sets))
    rng=np.random.default_rng(155)
    ci=[]
    for _ in range(3000):
        v=np.vstack([sets[i] for i in rng.integers(len(sets),size=len(sets))])
        ci.append(np.diff(np.percentile(v[:,[8,14]],[50,95],axis=0),axis=1).ravel())
    print('ci',np.percentile(ci,[2.5,97.5],axis=0))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze();compare('val')
    else:compare(sys.argv[1])
