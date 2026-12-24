from policy import *
from forecast import metrics,geometry,sample,unit
import csv
if __name__=='__main__':
    d=np.load('raw_rgb.npz');idx=d['idx'];r=d['raw'];ev=d['ev'];nt=48
    assert np.all(idx[:nt]<1152) and np.all(idx[nt:]>=1152)
    f=np.load('flights.npz')
    a=f['a'][idx];steps=r[0,:,0].astype(int)
    W,D=map(np.stack,zip(*(directions(j) for j in a[0,steps,13:19])))
    A=W[None,:,:3,3];B=D[None,:,:3,3]
    R=np.einsum('kij,nkj->nki',W[:,:3,:3],r[:,:,2:5])
    S=np.einsum('kij,nkj->nki',D[:,:3,:3],r[:,:,6:9])
    # Only the calibration partition uses known 3D locations. Fit one constant in metres.
    cal=np.nanmedian(np.linalg.norm(a[:nt,steps,1:4]+P-A,axis=-1)-r[:nt,:,5])
    print('bias correction mm',cal*1000,'median dt',np.median((r[:,:,1]-r[:,:,0])*8),'observations',r.shape)
    print('max physical differences labels',np.max(abs(ev[:,:,:4]-f['ev'][idx,:,:4]),axis=(0,1)))
    np.savetxt('cal.txt',[cal])
    mono=A+R*(r[:,:,5:6]+cal)-P;both=ray_pair(A,R,B,S)-P
    ok=np.linalg.norm(both-mono,axis=-1)<.025
    first=np.argmax((np.diff(mono[:,:,2],axis=1)>.006)&(mono[:,:-1,2]<.062),axis=1)+1
    print('first',np.unique(first,return_counts=True),'test detections',np.isfinite(mono[nt:,:,0]).sum(),np.isfinite(S[nt:,:,0]).sum(),mono[nt:,:,0].size)
    print('single, pair error p50/95 mm',[np.nanpercentile(np.linalg.norm(v[nt:]-a[nt:,steps,1:4],axis=-1)*1e3,[50,95]) for v in [mono,both]])
    phase=np.random.default_rng(342).integers(0,4,(len(r),1))
    side=(np.arange(len(steps))[None,:]%4==phase)&ok
    allobs=(steps*DT,mono,both,side,first,ok)
    out={}
    with open('rgb_score.csv','w') as fp:
        w=csv.writer(fp);w.writerow('n mode method total valid side_avg ms_left xy50_mm xy95_mm t50_ms t95_ms within10 x50_mm y50_mm'.split())
        for n in [4,6,8]:
            for mode in ['mono','early','full']:
                x,y,base,k,age=sample(allobs,ev,n,mode)
                model=Participant(n=n,mode=mode);wts=model.w
                p=predict(x,wts)
                out[f'{mode}_{n}']=np.c_[y,p,base,k,age][nt:]
                for method,pred in [('ballistic',base),('mlp',p)]:
                    mask=(np.arange(len(r))>=nt)&np.isfinite(pred).all(1)&(first>=4)
                    m=metrics(pred[mask],y[mask])
                    row=[n,mode,method,len(r)-nt,mask.sum(),round(k[mask].mean(),3),round(np.median(y[mask,2])-72,1),*m]
                    w.writerow(row)
                    if n==6:print(*row)
    np.savez_compressed('rgb_predictions.npz',**out)
