"""Metrics on paired Lab worlds: 8ms impulse means and endpoint velocity differences.
Drop setup and report sustained flight separately. Every episode contributes one value."""
import sys,json,numpy as np
from pathlib import Path
def data(file):
    r=np.load(file+'.npz'); tab=np.load(file+'-support.npz')
    meta=json.loads(Path(file+'-lab.json').read_text())
    out=[]
    for i,k in enumerate(sorted(tab.files,key=int)):
        x=tab[k]; m=meta[k]
        contact=np.nonzero(x[:,-1]>0)[0]
        if len(contact)<2:continue
        start=contact[min(4,len(contact)-2)]+1
        end=contact[-1]+1
        a=np.diff(x[:,6:9],axis=0,prepend=x[:1,6:9])/.008
        j=np.diff(a,axis=0,prepend=a[:1])/.008
        diff=x[:,:6]-x[12:28,:6].mean(0)
        obs=np.stack([np.linalg.norm(z,axis=1) for z in [diff[:,3:],diff[:,:3],a,j]],1)
        v=obs[start:end]
        ht=r['heights'][3,i,6:11]
        cnt=int(r['hits'][3,i,0])
        out.append(np.r_[int(k),cnt,r['heights'][3,i,10],cnt>=10 and np.max(abs(ht-.30))<=.05, m['blocked'],m['ticks']-m['pinched'],np.sqrt((v**2).mean(0)),v.max(0),np.percentile(v,95,axis=0),r['heights'][3,i,6:cnt+1].mean(),np.sqrt((obs[30:end]**2).mean(0))])
    return np.array(out),r['initial']
def report(files):
    np.set_printoptions(precision=3,suppress=True)
    ref=None
    for f in files:
        y,initial=data(f)
        np.savetxt(f+'-metrics.csv',y,delimiter=',',header='id,returns,z10,stable,blocked,grip_lost,F_rms,M_rms,a_rms,j_rms,F_max,M_max,a_max,j_max,F95,M95,a95,j95,zmean,F_all,M_all,a_all,j_all')
        print(f,'n',len(y),'returns',np.min(y[:,1]),'stable',int(y[:,3].sum()),'blocked,lost',y[:,4:6].sum(0),'median F M a j then max/p95/zmean/full',np.median(y[:,6:],0))
        if ref is None:ref=y;init=initial
        else:
            assert np.array_equal(init,initial)
            ok=(y[:,1]==ref[:,1])&(y[:,0]==ref[:,0])
            ratio=y[ok,6:10]/ref[ok,6:10]-1
            print('change %, median',np.median(ratio,0)*100,'better',(ratio<0).sum(0))
if __name__=='__main__':report(sys.argv[1:])
